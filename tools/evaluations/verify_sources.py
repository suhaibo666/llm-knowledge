"""Check selected source predicates at the pilot commits, without importing either project."""
import argparse
import ast
from pathlib import Path
import subprocess
import sys

from tools.evaluations.run import PINS, ROOT, git_show


def method(text, owner, name):
    cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == owner)
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)


def ordered(text, *parts):
    start = 0
    for part in parts:
        pos = text.find(part, start)
        if pos == -1:
            return False
        start = pos + len(part)
    return True


def reset_contract(text):
    """A generator in all() would skip later calls after False. Require the eager list."""
    actual = method(text, "MultiConnector", "reset_cache")
    expected = ast.parse("results = [c.reset_cache() is not False for c in self._connectors]\nreturn all(results)")
    return [ast.dump(n) for n in actual.body] == [ast.dump(n) for n in expected.body]


def vllm(read):
    def body(file, owner, name):
        return ast.unparse(method(read("vllm/" + file + ".py"), owner, name))

    config = read("vllm/config/vllm.py")
    core = read("vllm/v1/engine/core.py")
    yield "V01", ("self.scheduler_config.async_scheduling = True" in config
                  and "self.step if self.batch_queue is None else self.step_with_batch_queue" in core)
    yield "V02", ordered(body("v1/worker/gpu/spec_decode/rejection_sampler",
                              "RejectionSampler", "_verify"),
                         "self.sampler.apply_sampling_params(", "rejection_sample(")
    yield "V03", ("self._verify_quantization()" in body("config/model", "ModelConfig", "__post_init__")
                  and "resolve_quantization_config(" in body("engine/arg_utils", "EngineArgs", "__post_init__"))
    yield "V04", ordered(body("model_executor/layers/quantization/kv_cache",
                              "BaseKVCacheMethod", "process_weights_after_loading"),
                         "layer._q_scale.copy_(k_scale)", "if layer.q_scale > 0.0:",
                         "q_scale = 1.0", "layer._q_scale.copy_(q_scale)")
    yield "V05", ("if self.use_pp:\n            self.pp_handler = PPHandler(" in
                  read("vllm/v1/worker/gpu/model_runner.py")
                  and "parallel_config.pipeline_parallel_size > 1" in
                  body("config/vllm", "VllmConfig", "_get_dbo_unsupported_features"))
    yield "V06", "def dispatch_cudagraph(" in body("v1/worker/gpu_model_runner", "GPUModelRunner",
                                                     "_determine_batch_execution_and_padding")
    yield "V07", ('custom_ops.append("none")' in config and
                  '["native"] if using_inductor' in read("vllm/platforms/cuda.py"))
    yield "V08", ("ParallelConfig.sync_dp_state" in ast.unparse(
        method(core, "DPEngineCoreProc", "_has_global_unfinished_reqs"))
        and method(core, "EngineCoreProc", "pause_scheduler") is not None)
    name = "_eep_scale_up_before_kv_init"
    yield "V09", ("raise NotImplementedError" in ast.unparse(method(core, "EngineCore", name))
                  and "worker_type='new'" in ast.unparse(method(core, "DPEngineCoreProc", name)))
    connectors = "vllm/distributed/kv_transfer/kv_connector/v1/"
    yield "X08/vLLM", ordered(
        read("vllm/benchmarks/serve.py"), "def calculate_metrics(", "tpot = 0.0",
        "if output_len > 1:", "tpots.append(tpot)", "all_tpots.append(tpot)",
        "valid_metrics.append(all_tpots)", "good_completed += 1",
        "request_goodput=good_completed / dur_s")
    yield "X06/vLLM", (
        reset_contract(read(connectors + "multi_connector.py"))
        and "self.connector.reset_cache() is False" in
        body("v1/core/sched/scheduler", "Scheduler", "reset_connector_cache")
        and ordered(read(connectors + "mooncake/store/worker.py"),
                    "request_queue.join()", "self.store_worker.store.remove_all(force=True)",
                    "self.socket.send(RESP_OK)", "except Exception", "self.socket.send(RESP_ERR)"))
    yield "X01/vLLM", "self.store.batch_is_exist(candidate_keys)" in read(
        "vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker.py")


def mooncake(read):
    master = read("mooncake-store/src/master_service.cpp")
    yield "X06/Mooncake", (
        "return to_py_ret(removeAll_internal(force));" in read("mooncake-store/src/real_client.cpp")
        and "static_cast<int64_t>(toInt(exp.error()))" in read("mooncake-store/include/common/result.h"))
    yield "M05", ("ErrorCode::REPLICA_IS_NOT_READY" in master and
                  ordered(read("mooncake-store/src/client_service.cpp"),
                          "if (err == ErrorCode::OBJECT_ALREADY_EXISTS)", "return {};"))
    yield "X01/Mooncake", ordered(master, "MasterService::BatchExistKey(",
                                  "/*grant_lease=*/true", "MasterService::BatchProbeKey(",
                                  "/*grant_lease=*/false", "MasterService::BatchExistKeyImpl(",
                                  "if (!HasReadableReplica(metadata))", "if (grant_lease)",
                                  "metadata.GrantReadLease(")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT.parent.parent / "97-llm"
    parser.add_argument("--vllm", type=Path, default=base / "vllm")
    parser.add_argument("--mooncake", type=Path, default=base / "Mooncake")
    args = parser.parse_args()
    failed = False
    for code, path, checks in [("V", args.vllm, vllm), ("M", args.mooncake, mooncake)]:
        pin = PINS[code]
        try:
            subprocess.run(["git", "-C", str(path), "cat-file", "-e", pin + "^{commit}"],
                           check=True, stderr=subprocess.PIPE)
        except (OSError, subprocess.CalledProcessError):
            print("未核验，缺少仓库或提交", path, pin, file=sys.stderr)
            failed = True
            continue
        try:
            for key, ok in checks(lambda name: git_show(path, pin, name)):
                print(key, pin[:8], "匹配" if ok else "需复核")
                failed |= not ok
        except (SyntaxError, RuntimeError, subprocess.CalledProcessError) as exc:
            print("源码检查中断", path, exc, file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
