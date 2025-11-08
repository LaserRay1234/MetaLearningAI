import copy
import torch

def clone_state_dict(model):
    return {k: v.clone().detach() for k, v in model.state_dict().items()}

def load_state_dict_to(model, state_dict):
    sd = model.state_dict()
    for k in sd.keys():
        sd[k].copy_(state_dict[k])


class Reptile:
    """Simple Reptile meta-learner.

    Outer loop does: theta <- theta + meta_lr * (theta_i - theta)
    where theta_i is parameters after inner adaptation on a sampled task.
    """
    def __init__(self, model, inner_steps=5, inner_lr=0.01, meta_lr=1.0, device=None):
        self.model = model
        self.inner_steps = inner_steps
        self.inner_lr = inner_lr
        self.meta_lr = meta_lr
        self.device = device or torch.device("cpu")

    def adapt_on_task(self, loss_fn, x_spt, y_spt):
        # Clone model and optimizer state for inner-loop adaptation
        inner_model = copy.deepcopy(self.model).to(self.device)
        opt = torch.optim.SGD(inner_model.parameters(), lr=self.inner_lr)

        inner_model.train()
        for _ in range(self.inner_steps):
            opt.zero_grad()
            preds = inner_model(x_spt)
            loss = loss_fn(preds, y_spt)
            loss.backward()
            opt.step()

        return inner_model

    def meta_update(self, inner_model):
        # theta <- theta + meta_lr * (theta_i - theta)
        # implemented as in-place parameter updates
        with torch.no_grad():
            for p, p_i in zip(self.model.parameters(), inner_model.parameters()):
                p.data.add_(self.meta_lr * (p_i.data - p.data))

    def step(self, loss_fn, x_spt, y_spt):
        inner_model = self.adapt_on_task(loss_fn, x_spt, y_spt)
        self.meta_update(inner_model)
