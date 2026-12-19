import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "scripts"))
import argparse
import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function, schedule
from model import build_model, make_loaders

parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=['basic', 'loop', 'memory', 'gradients'])
mode = parser.parse_args().mode
torch.manual_seed(42)
net = build_model()
criterion = nn.CrossEntropyLoss()
if mode == 'basic':
    x, y = next(iter(make_loaders()[0]))
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        criterion(net(x), y).backward()
    print(prof.key_averages().table(sort_by='cpu_time_total', row_limit=10))
elif mode == 'loop':
    loader, _ = make_loaders()
    batches = iter(loader)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    def save_trace(prof):
        prof.export_chrome_trace('loop.trace.json')
        print('saved loop.trace.json')
    with profile(activities=[ProfilerActivity.CPU], schedule=schedule(wait=1, warmup=1, active=3), on_trace_ready=save_trace) as prof:
        for _ in range(5):
            with record_function('load_batch'):
                x, y = next(batches)
            with record_function('forward'):
                loss = criterion(net(x), y)
            with record_function('backward'):
                optimizer.zero_grad()
                loss.backward()
            with record_function('optimizer_step'):
                optimizer.step()
            prof.step()
    print(prof.key_averages().table(sort_by='cpu_time_total', row_limit=10))
elif mode == 'memory':
    for size in (64, 1024):
        x, y = next(iter(make_loaders(batch_size=size)[0]))
        net.zero_grad(set_to_none=True)
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            criterion(net(x), y).backward()
        print(f'batch_size={len(y)}')
        print(prof.key_averages().table(sort_by='self_cpu_memory_usage', row_limit=8))
else:
    x, y = next(iter(make_loaders()[0]))
    criterion(net(x), y).backward()
    for name, parameter in net.named_parameters():
        if name.endswith('weight'):
            print(f'{name}: grad norm = {parameter.grad.norm().item():.6g}')
    total = torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
    print(f'total gradient norm before clipping = {total:.6g}')
