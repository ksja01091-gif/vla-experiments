import torch
from xenoarm import serving

serve=serving.serve
class FixedNoise:
    def __init__(self,policy): self.policy=policy
    def infer(self,obs):
        obs=dict(obs)
        seed,step=obs.pop("_holder_noise")
        g=torch.Generator(device="cuda").manual_seed(77700000+int(seed)*1000+int(step))
        # Team K60 predicts 10 actions; the previous evaluation took its first 10 from a 50-action chunk.
        # Use the corresponding noise rows from that same seeded 50-action draw.
        noise=torch.randn((50,32),generator=g,device="cuda")[:10].cpu().numpy()
        return self.policy.infer(obs,noise=noise)
def wrap(policy,host,port,metadata):
    return serve(FixedNoise(policy),host,port,metadata)
serving.serve=wrap
if __name__=="__main__":
    serving.main()
