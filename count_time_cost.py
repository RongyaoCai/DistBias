import torch
import time
import numpy as np
from utils.HarmNorm import HarmNorm


def count_time_cost(loss_fn, batch_size=100, horizon=96, channel=6, iters=500, warmup=50, device='cpu'):
    # 1. 锁定单线程，确保不同环境下结果的可比性（非常重要！）
    torch.set_num_threads(1)

    # # 2. 初始化 Loss 模块
    # loss_fn = HarmNorm(
    #     alpha=0.5, beta=0.3,
    #     gamma=0.2, norm='l1',
    #     decomp='wavelet',
    #     use_harm=True
    # ).to(device)

    # 3. 构造输入数据
    input1 = torch.randn(batch_size, horizon, channel).to(device)
    input2 = torch.randn(batch_size, horizon, channel).to(device)

    # 4. 热身阶段 (Warm-up)
    # 消除缓存缺失、算子初始化带来的延迟
    for _ in range(warmup):
        _ = loss_fn(input1, input2)

    # 5. 正式测试
    costs = []
    for _ in range(iters):
        start = time.perf_counter()
        _ = loss_fn(input1, input2)
        end = time.perf_counter()
        costs.append(end - start)

    # 6. 计算统计指标
    avg_cost_ms = np.mean(costs) * 1000
    std_cost_ms = np.std(costs) * 1000
    throughput = batch_size / np.mean(costs)

    print(f"{'=' * 40}")
    print(f"Benchmark Results (Threads=1, Iters={iters})")
    print(f"{'-' * 40}")
    print(f"Batch Size:      {batch_size}")
    print(f"Sequence Length: {horizon}")
    print(f"Channels:        {channel}")
    print(f"{'-' * 40}")
    print(f"Avg Time/Batch:  {avg_cost_ms:.4f} ms")
    print(f"Std Deviation:   {std_cost_ms:.4f} ms")
    print(f"Avg Time/Sample: {avg_cost_ms / batch_size:.6f} ms")
    print(f"Throughput:      {throughput:.2f} samples/s")
    print(f"{'=' * 40}")


if __name__ == "__main__":

    device = 'cpu'

    loss_fn = HarmNorm(
        alpha=0.5, beta=0.3,
        gamma=0.2, norm='l1',
        decomp='wavelet',
        use_harm=True
    ).to(device)

    count_time_cost(
        loss_fn=loss_fn,
        batch_size=100,
        horizon=96,
        channel=6,
        iters=500,
        warmup=50,
        device=device
    )