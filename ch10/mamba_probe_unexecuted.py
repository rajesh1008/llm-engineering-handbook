"""Optional GPU smoke test, not run at CP-0015. Pin source revision and environment first."""
import torch
from mamba_ssm import Mamba

def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA environment required for this probe')
    torch.manual_seed(47)
    layer=Mamba(d_model=64,d_state=16,d_conv=4,expand=2).cuda().eval()
    x=torch.randn(2,128,64,device='cuda')
    with torch.inference_mode():
        y=layer(x)
    assert y.shape==x.shape and torch.isfinite(y).all()
    torch.cuda.synchronize()
    print('shape',tuple(y.shape),'device',torch.cuda.get_device_name(),'torch',torch.__version__)
if __name__=='__main__': main()
