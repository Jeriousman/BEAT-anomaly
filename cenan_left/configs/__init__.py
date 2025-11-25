import importlib
from argparse import Namespace
from ast import literal_eval
from util.net import get_timepc


def get_cfg_left(opt_terminal):
	opt_terminal.cfg_path_left = "configs/vitad/vitad_visa_left.py"
	opt_terminal.cfg_path_left = opt_terminal.cfg_path_left.split('.')[0].replace('/', '.')
	opt_terminal.cfg_path_right = None
	opt_terminal.cfg_path_center = None

	dataset_lib = importlib.import_module(opt_terminal.cfg_path_left)
	cfg = dataset_lib.cfg()
	# cfg = dataset_lib.cfg().__dict__
	# cfg_terms = {k: v for k, v in cfg_terms.items() if not k.startswith('_')}
	# ks = list(cfg_terms.keys())
	# for k in ks:
	# 	if k.startswith('_'):
	# 		del cfg_terms[k]
	# cfg = Namespace(**dataset_lib.__dict__)
	# cfg = Namespace(**cfg_terms)
	for key, val in opt_terminal.__dict__.items():
		cfg.__setattr__(key, val)
	
	cfg.command = f'python3 -m torch.distributed.launch --nproc_per_node=$nproc_per_node --nnodes=$nnodes --node_rank=$node_rank --master_addr=$master_addr --master_port=$master_port --use_env run.py -c {cfg.cfg_path_left} -m {cfg.mode} --sleep {cfg.sleep} --memory {cfg.memory} --dist_url {cfg.dist_url} --logger_rank {cfg.logger_rank} {" ".join(cfg.opts)}'
	for opt in cfg.opts:
		cfg_ghost = cfg
		ks, v = opt.split('=')
		ks = ks.split('.')
		try:
			v = literal_eval(v)
		except:
			v = v
		for i, k in enumerate(ks):
			if i == len(ks) - 1:
				if isinstance(cfg_ghost, dict):
					cfg_ghost[k] = v
				else:
					cfg_ghost.__setattr__(k, v)
			else:
				if k not in cfg_ghost:
					cfg_ghost.__setattr__(k, Namespace())
				cfg_ghost = cfg_ghost.__dict__[k]
	cfg.task_start_time = get_timepc()
	print("PTZ left model is activated!")
	return cfg


def get_cfg_right(opt_terminal):
	opt_terminal.cfg_path_right = "configs/vitad/vitad_visa_right.py"
	opt_terminal.cfg_path_right = opt_terminal.cfg_path_right.split('.')[0].replace('/', '.')
	opt_terminal.cfg_path_left = None
	opt_terminal.cfg_path_center = None
	dataset_lib = importlib.import_module(opt_terminal.cfg_path_right)
	cfg = dataset_lib.cfg()
	# cfg = dataset_lib.cfg().__dict__
	# cfg_terms = {k: v for k, v in cfg_terms.items() if not k.startswith('_')}
	# ks = list(cfg_terms.keys())
	# for k in ks:
	# 	if k.startswith('_'):
	# 		del cfg_terms[k]
	# cfg = Namespace(**dataset_lib.__dict__)
	# cfg = Namespace(**cfg_terms)
	for key, val in opt_terminal.__dict__.items():
		cfg.__setattr__(key, val)
	
	cfg.command = f'python3 -m torch.distributed.launch --nproc_per_node=$nproc_per_node --nnodes=$nnodes --node_rank=$node_rank --master_addr=$master_addr --master_port=$master_port --use_env run.py -c {cfg.cfg_path_right} -m {cfg.mode} --sleep {cfg.sleep} --memory {cfg.memory} --dist_url {cfg.dist_url} --logger_rank {cfg.logger_rank} {" ".join(cfg.opts)}'
	for opt in cfg.opts:
		cfg_ghost = cfg
		ks, v = opt.split('=')
		ks = ks.split('.')
		try:
			v = literal_eval(v)
		except:
			v = v
		for i, k in enumerate(ks):
			if i == len(ks) - 1:
				if isinstance(cfg_ghost, dict):
					cfg_ghost[k] = v
				else:
					cfg_ghost.__setattr__(k, v)
			else:
				if k not in cfg_ghost:
					cfg_ghost.__setattr__(k, Namespace())
				cfg_ghost = cfg_ghost.__dict__[k]
	cfg.task_start_time = get_timepc()
	print("PTZ right model is activated!")
	return cfg


def get_cfg_center(opt_terminal):
	opt_terminal.cfg_path_center = "configs/vitad/vitad_visa_center.py"
	# opt_terminal.cfg_path_center = "configs/vitad/vitad_visa_center.py"
	opt_terminal.cfg_path_center = opt_terminal.cfg_path_center.split('.')[0].replace('/', '.')
	opt_terminal.cfg_path_right = None
	opt_terminal.cfg_path_left = None
	dataset_lib = importlib.import_module(opt_terminal.cfg_path_center)
	cfg = dataset_lib.cfg()
	# cfg = dataset_lib.cfg().__dict__
	# cfg_terms = {k: v for k, v in cfg_terms.items() if not k.startswith('_')}
	# ks = list(cfg_terms.keys())
	# for k in ks:
	# 	if k.startswith('_'):
	# 		del cfg_terms[k]
	# cfg = Namespace(**dataset_lib.__dict__)
	# cfg = Namespace(**cfg_terms)
	for key, val in opt_terminal.__dict__.items():
		cfg.__setattr__(key, val)
	
	cfg.command = f'python3 -m torch.distributed.launch --nproc_per_node=$nproc_per_node --nnodes=$nnodes --node_rank=$node_rank --master_addr=$master_addr --master_port=$master_port --use_env run.py -c {cfg.cfg_path_center} -m {cfg.mode} --sleep {cfg.sleep} --memory {cfg.memory} --dist_url {cfg.dist_url} --logger_rank {cfg.logger_rank} {" ".join(cfg.opts)}'
	for opt in cfg.opts:
		cfg_ghost = cfg
		ks, v = opt.split('=')
		ks = ks.split('.')
		try:
			v = literal_eval(v)
		except:
			v = v
		for i, k in enumerate(ks):
			if i == len(ks) - 1:
				if isinstance(cfg_ghost, dict):
					cfg_ghost[k] = v
				else:
					cfg_ghost.__setattr__(k, v)
			else:
				if k not in cfg_ghost:
					cfg_ghost.__setattr__(k, Namespace())
				cfg_ghost = cfg_ghost.__dict__[k]
	cfg.task_start_time = get_timepc()
	print("PTZ center model is activated!")
	return cfg



if __name__ == '__main__':
	import argparse
	parser = argparse.ArgumentParser()
	parser.add_argument('-c', '--cfg_path', default='configs/RD_test/rd_mvtec.py')
	parser.add_argument('-m', '--mode', default='train', choices=['train', 'test'])
	parser.add_argument('--sleep', type=int, default=-1)
	parser.add_argument('--memory', type=int, default=-1)
	parser.add_argument('--dist_url', default='env://', type=str, help='url used to set up distributed training')
	parser.add_argument('--logger_rank', default=0, type=int, help='GPU id to use.')
	parser.add_argument('opts', help='path.key=value', default=None, nargs=argparse.REMAINDER, )
	cfg_terminal = parser.parse_args()

	cfg = get_cfg(cfg_terminal)
	print(cfg)
