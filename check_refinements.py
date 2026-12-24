"""CPU smoke tests for all Problem 3 variants, before launching long training."""
from dataclasses import asdict
import torch
import model_refined as m
from model import GPT as BaselineGPT
from model_config import GPTConfig as BaselineConfig, check_model_rules
from model_refined_config import GPTConfig, VARIANTS

def main():
    torch.set_num_threads(1)
    x=torch.randint(512,(2,8))
    other=x.clone()
    other[:,4:]=(other[:,4:]+1)%512
    y=torch.randint(512,x.shape)
    torch.manual_seed(2026)
    baseline=BaselineGPT(BaselineConfig()).eval()
    with torch.no_grad():
        reference=baseline(x)
    for name in VARIANTS:
        torch.manual_seed(2026)
        cfg=GPTConfig(variant=name)
        model=m.GPT(cfg).eval()
        _,count=check_model_rules(model,cfg,"model_refined")
        assert count==cfg.expected_parameters(), (name,count,cfg.expected_parameters())
        assert model.lm_head.weight is model.wte.weight
        with torch.no_grad():
            a,b=model(x),model(other)
            assert a.shape==(2,8,512)
            assert torch.isfinite(a).all()
            torch.testing.assert_close(a[:,:4],b[:,:4],atol=1e-5,rtol=1e-5)
            if name in ("lr","dropout"):
                torch.testing.assert_close(a,reference,atol=1e-5,rtol=1e-5)
            recreated=m.GPT(GPTConfig(**asdict(cfg))).eval()
            recreated.load_state_dict(model.state_dict(),strict=True)
            torch.testing.assert_close(a,recreated(x))
            out=m.generate(model,x,2)
            assert out.shape==(2,10)
            assert torch.equal(out[:,:8],x)
            assert model.training is False
        model.train()
        optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
        assert torch.isfinite(torch.tensor(m.train_step(model,optimizer,x,y)))
        print(f"{name}: PASS, {count:,} parameters",flush=True)

if __name__=="__main__":
    main()
