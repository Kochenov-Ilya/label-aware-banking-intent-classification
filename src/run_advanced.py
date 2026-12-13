"""Independent block launcher. Validation only; official test is never scored."""
import argparse
from pathlib import Path
import torch
from .advanced_common import BLOCKS
from .data import SEEDS,SHOTS


def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--block',choices=BLOCKS,required=True)
    p.add_argument('--device',choices=['auto','cuda','cpu'],default='auto'); p.add_argument('--shots',nargs='+',type=int,default=list(SHOTS)); p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS)); p.add_argument('--qwen-batch',type=int,default=32)
    p.add_argument('--setfit-batch',type=int,default=16); p.add_argument('--setfit-iterations',type=int,default=5)
    p.add_argument('--epochs',type=int,default=4); p.add_argument('--classes-per-batch',type=int,default=8); p.add_argument('--no-gradient-checkpointing',action='store_true'); p.add_argument('--path-output')
    a=p.parse_args(); torch.set_num_threads(2)
    if not set(a.shots)<=set(SHOTS) or not set(a.seeds)<=set(SEEDS) or len(set(a.shots))!=len(a.shots) or len(set(a.seeds))!=len(a.seeds): p.error('Only unique shots 5/10 and seeds 42/123/777 allowed')
    if min(a.qwen_batch,a.setfit_batch,a.setfit_iterations,a.epochs)<1 or a.classes_per_batch<2: p.error('Invalid batch/epoch settings')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): p.error('CUDA not available')
    print('Block:',a.block,'Device:',torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU',flush=True)
    if a.block=='qwen':
        from .qwen_advanced import run
        out=run(a.root,device,a.qwen_batch,a.shots,a.seeds)
    elif a.block=='setfit':
        from .setfit_advanced import run
        out=run(a.root,device,a.shots,a.seeds,a.setfit_iterations,a.setfit_batch)
    else:
        from .e2e_advanced import run
        out=run(a.root,device,a.shots,a.seeds,a.epochs,a.classes_per_batch,not a.no_gradient_checkpointing)
    if a.path_output: Path(a.path_output).write_text(str(out))

if __name__=='__main__': main()
