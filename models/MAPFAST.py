import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision.io import read_image

from utils import MAPFASTER, InceptionClassificationNet, get_transition, prepare

class MAPFAST:
	'''
	MAPFAST (Ren et al., "MAPFAST: A Deep Algorithm Selector for Multi Agent Path Finding using Shortest Path Embeddings").
	yaml_details: instance -> {'SOLVER': fastest, solver: seconds or -1}. model: mapfast (the Inception network) or
	mapfaster; encoding: see utils.prepare; schedule: None (Adam at lr) or mapfaster (its repository's fastai training).
	'''
	def __init__(self, device, yaml_details, input_location, mapping, augmentation=1, model='mapfast', encoding='resize',
				 lr=0.001, schedule=None):
		self.device = device
		self.yaml_details = yaml_details
		self.input_location = input_location
		self.augmentation = augmentation
		self.mapping = mapping
		self.inv_mapping = {v: k for k, v in mapping.items()}
		self.files = {i + '_' + str(k): i for i in yaml_details for k in range(augmentation)}
		self.model, self.encoding, self.lr, self.schedule = model, encoding, lr, schedule

	def get_train_valid_test_list(self):
		'''80:10:10 split over instances, so no augmented copy of a held-out one is trained on. Returns (train, test, valid).'''
		file_list = sorted(self.yaml_details)
		random.shuffle(file_list)
		train_size = (1 + (len(file_list) // 100)) * 80
		valid_size = (len(file_list) - train_size) // 2
		train_list = [i + '_' + str(k) for i in file_list[:train_size] for k in range(self.augmentation)]
		valid_list = [i + '_0' for i in file_list[train_size:train_size + valid_size]]
		test_list = [i + '_0' for i in file_list[train_size + valid_size:]]
		if self.augmentation > 1:
			# otherwise an instance's copies share batches
			random.shuffle(train_list)
		return train_list, test_list, valid_list

	def network(self, cl_units, fin_pred_units, pair_units):
		if self.model == 'mapfaster':
			return MAPFASTER(len(self.mapping))
		return InceptionClassificationNet(cl_units, fin_pred_units, pair_units, solvers=len(self.mapping))

	def times(self, file_name):
		return [self.yaml_details[file_name][self.inv_mapping[i]] for i in range(len(self.mapping))]

	def compute_y2(self, file_name):
		'''Finish-prediction targets: 1 per solver that solved it.'''
		return np.asarray([float(t != -1) for t in self.times(file_name)])

	def compute_y3(self, file_name):
		'''Pairwise targets: for i < j, 1 if solver i is at least as fast as j (unsolved = 400 s).'''
		t = [400 if x == -1 else x for x in self.times(file_name)]
		return np.asarray([float(t[i] <= t[j]) for i in range(len(t)) for j in range(i + 1, len(t))])

	def batches(self, names, batch_size):
		'''Yields (names, images, best solver, finish, pairwise) batches.'''
		for i in range(0, len(names), batch_size):
			batch = names[i:i + batch_size]
			X, Y1, Y2, Y3 = [], [], [], []
			for f in batch:
				kk = self.files[f]
				image = prepare(read_image(self.input_location + kk[:-4] + 'png'), self.encoding)
				X.append(get_transition(image, int(f.split('_')[-1])))
				Y1.append(self.mapping[self.yaml_details[kk]['SOLVER']])
				Y2.append(self.compute_y2(kk))
				Y3.append(self.compute_y3(kk))
			yield batch, np.asarray(X), np.asarray(Y1), np.asarray(Y2), np.asarray(Y3)

	def validate(self, net, names, batch_size):
		'''(Accuracy, mean cross-entropy) of the best-solver output.'''
		correct, loss = 0, 0.0
		with torch.no_grad():
			for _, X, Y1, _, _ in self.batches(names, batch_size):
				out = net(torch.from_numpy(X).float().to(self.device))['cl']
				correct += int((out.argmax(dim=1).cpu().numpy() == Y1).sum())
				loss += F.cross_entropy(out, torch.tensor(Y1).to(self.device), reduction='sum').item()
		return correct / len(names), loss / len(names)

	def train_model(self, train_list, valid_list, model_loc=None, model_name=None, batch_size=16, epochs=10, cl_units=1, fin_pred_units=1, pair_units=1):
		'''Saves every epoch, the latest as model_<name>_last.pth and the most accurate on validation as model_<name>_best.pth.'''
		if model_loc:
			os.makedirs(model_loc, exist_ok=True)
		save = lambda suffix: model_name and model_loc and torch.save(net.state_dict(), model_loc + 'model_' + model_name + suffix)

		net = self.network(cl_units, fin_pred_units, pair_units)
		net.to(self.device)
		bce = nn.BCEWithLogitsLoss()
		steps = (len(train_list) + batch_size - 1) // batch_size
		if self.schedule == 'mapfaster':
			# fastai's fit_one_cycle(epochs, lr_max=lr): Adam(0.9, 0.99, eps 1e-5), weight decay 0.01, shuffled full batches,
			# EarlyStopping on validation loss (min_delta 0.01, patience 2)
			steps = len(train_list) // batch_size
			optimizer = optim.AdamW(net.parameters(), lr=self.lr, betas=(0.9, 0.99), eps=1e-5, weight_decay=0.01)
			scheduler = optim.lr_scheduler.OneCycleLR(optimizer, self.lr, total_steps=epochs * steps, pct_start=0.25,
													  div_factor=25, final_div_factor=1e5 / 25, base_momentum=0.85, max_momentum=0.95)
			best_loss, wait = float('inf'), 0
		else:
			optimizer = optim.Adam(net.parameters(), lr=self.lr)
		best_accuracy = None
		for i in range(epochs):
			if self.schedule == 'mapfaster':
				random.shuffle(train_list)
			run_loss = 0.0
			for j, (names, X, Y1, Y2, Y3) in enumerate(self.batches(train_list[:steps * batch_size], batch_size), 1):
				outs = net(torch.from_numpy(X).float().to(self.device))
				losses = []
				if cl_units:
					losses.append(F.cross_entropy(outs['cl'], torch.tensor(Y1).to(self.device)))
				if fin_pred_units:
					losses.append(bce(outs['fin'], torch.tensor(Y2).to(self.device)))
				if pair_units:
					losses.append(bce(outs['pair'], torch.tensor(Y3).to(self.device)))
				batch_loss = sum(losses)
				optimizer.zero_grad()
				batch_loss.backward()
				optimizer.step()
				if self.schedule == 'mapfaster':
					scheduler.step()
				run_loss += batch_loss.item()
				if j % 50 == 0:
					print('Epoch {} | Step {}/{} | avg loss {:.4f} | batch loss {:.4f}'.format(
						i, j, steps, run_loss / j, batch_loss.item()), flush=True)

			print('Epoch {} complete | mean loss {:.4f}'.format(i, run_loss / steps), flush=True)
			save('_epoch_' + str(i) + '.pth')
			save('_last.pth')

			if cl_units and valid_list:
				net.eval()
				accuracy, loss = self.validate(net, valid_list, batch_size)
				net.train()
				print('Epoch {} validation | accuracy {:.4f} | loss {:.4f}'.format(i, accuracy, loss), flush=True)
				if best_accuracy is None or accuracy > best_accuracy:
					best_accuracy, best_epoch = accuracy, i
					save('_best.pth')
				if self.schedule == 'mapfaster':
					best_loss, wait = (loss, 0) if loss < best_loss - 0.01 else (best_loss, wait + 1)
					if wait >= 2:
						print('Early stopping after epoch {}'.format(i), flush=True)
						break

		if best_accuracy is not None:
			print('Best epoch {} | validation accuracy {:.4f}'.format(best_epoch, best_accuracy), flush=True)
		return net

	def test_model(self, test_list, model_loc, model_name, batch_size=16, cl_units=1, fin_pred_units=1, pair_units=1):
		'''Returns {name: {'best': [pred, true], solver: [pred, true], pair index: pred}} for the heads it has.'''
		net = self.network(cl_units, fin_pred_units, pair_units)
		net.to(self.device)
		net.load_state_dict(torch.load(model_loc + model_name, map_location=torch.device(self.device)))
		net.eval()

		predictions = {}
		with torch.no_grad():
			for names, X, Y1, Y2, Y3 in self.batches(test_list, batch_size):
				outs = {k: v.cpu() for k, v in net(torch.from_numpy(X).float().to(self.device)).items()}
				for i, name in enumerate(names):
					p = predictions[name] = {}
					if cl_units:
						p['best'] = [int(outs['cl'][i].argmax()), int(Y1[i])]
					if fin_pred_units:
						for s, out in enumerate(outs['fin'][i]):
							p[self.inv_mapping[s]] = [int(out >= 0), int(Y2[i][s])]
					if pair_units:
						for s, out in enumerate(outs['pair'][i]):
							p[s] = int(out >= 0)
		return predictions
