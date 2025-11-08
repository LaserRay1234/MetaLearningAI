"""Reptile meta-learning demo runner.

Run `python meta.py` to execute a short demo using sine-wave regression tasks.

This file is designed to be simple and educational rather than highly optimized.
"""

import argparse
import torch
import torch.nn as nn
from model import SmallMLP
from reptile import Reptile
from utils import sample_sine_task

def evaluate(model, loss_fn, x, y, device):
	model.to(device)
	model.eval()
	with torch.no_grad():
		preds = model(x.to(device))
		return loss_fn(preds, y.to(device)).item()


def main(args=None):
	parser = argparse.ArgumentParser()
	parser.add_argument('--meta-iters', type=int, default=50)
	parser.add_argument('--inner-steps', type=int, default=5)
	parser.add_argument('--inner-lr', type=float, default=0.01)
	parser.add_argument('--meta-lr', type=float, default=0.1)
	parser.add_argument('--k-spt', type=int, default=10)
	parser.add_argument('--k-qry', type=int, default=10)
	parser.add_argument('--device', type=str, default='cpu')
	parsed = parser.parse_args(args=args)

	device = torch.device(parsed.device)

	# model and meta-learner
	model = SmallMLP()
	reptile = Reptile(model, inner_steps=parsed.inner_steps, inner_lr=parsed.inner_lr, meta_lr=parsed.meta_lr, device=device)
	loss_fn = nn.MSELoss()

	print(f"Starting Reptile demo: device={device}, meta_iters={parsed.meta_iters}")

	for it in range(1, parsed.meta_iters + 1):
		# sample a task
		x_spt, y_spt, x_qry, y_qry = sample_sine_task(k_spt=parsed.k_spt, k_qry=parsed.k_qry)

		# perform a Reptile meta-step (inner adaptation on support set and outer update)
		reptile.step(loss_fn, x_spt.to(device), y_spt.to(device))

		# for monitoring, evaluate adapted model on the query set by adapting a copy
		adapted = reptile.adapt_on_task(loss_fn, x_spt.to(device), y_spt.to(device))
		qry_loss = evaluate(adapted, loss_fn, x_qry, y_qry, device)

		if it % max(1, parsed.meta_iters // 10) == 0 or it <= 5:
			print(f"Iter {it:3d}/{parsed.meta_iters}: query_loss={qry_loss:.6f}")

	# final quick evaluation on a fresh task
	x_spt, y_spt, x_qry, y_qry = sample_sine_task(k_spt=parsed.k_spt, k_qry=parsed.k_qry)
	adapted = reptile.adapt_on_task(loss_fn, x_spt.to(device), y_spt.to(device))
	final_loss = evaluate(adapted, loss_fn, x_qry, y_qry, device)
	print(f"Final adapted query loss on a new task: {final_loss:.6f}")


if __name__ == '__main__':
	main()

