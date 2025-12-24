
import os
import random
import logging
import datetime
import sys
import json
import csv
import pandas as pd
import joblib
import pickle
import lmdb
import subprocess
import torch
from Bio import PDB, SeqRecord, SeqIO, Seq
from Bio.PDB import PDBExceptions
from Bio.PDB import Polypeptide
from torch.utils.data import Dataset
from tqdm.auto import tqdm
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

# 将父目录添加到 Python 搜索路径
sys.path.append(parent_dir)
from diffab.utils.protein  import parsers, constants

from ._base import register_dataset
# python diffab/datasets/direct.py --chothia_dir ./data/all_structures/chothia --split train
def nan_to_empty_string(val):
    if val != val or not val:
        return ''
    else:
        return val


def nan_to_none(val):
    if val != val or not val:
        return None
    else:
        return val


def split_sabdab_delimited_str(val):
    if not val:
        return []
    else:
        return [s.strip() for s in val.split('|')]


def parse_sabdab_resolution(val):
    if val == 'NOT' or not val or val != val:
        return None
    elif isinstance(val, str) and ',' in val:
        return float(val.split(',')[0].strip())
    else:
        return float(val)


def _aa_tensor_to_sequence(aa):
    return ''.join([Polypeptide.index_to_one(a.item()) for a in aa.flatten()])
def _label_heavy_chain_cdr(data, seq_map, max_cdr3_length=30):
    if data is None or seq_map is None:
        return data, seq_map

    # Add CDR labels
    cdr_flag = torch.zeros_like(data['aa'])
    for position, idx in seq_map.items():
        resseq = position[1]
        cdr_type = constants.ChothiaCDRRange.to_cdr('H', resseq)
        if cdr_type is not None:
            cdr_flag[idx] = cdr_type
    data['cdr_flag'] = cdr_flag

    # Add CDR sequence annotations
    data['H1_seq'] = _aa_tensor_to_sequence( data['aa'][cdr_flag == constants.CDR.H1] )
    data['H2_seq'] = _aa_tensor_to_sequence( data['aa'][cdr_flag == constants.CDR.H2] )
    data['H3_seq'] = _aa_tensor_to_sequence( data['aa'][cdr_flag == constants.CDR.H3] )

    cdr3_length = (cdr_flag == constants.CDR.H3).sum().item()
    # Remove too long CDR3
    if cdr3_length > max_cdr3_length:
        cdr_flag[cdr_flag == constants.CDR.H3] = 0
        logging.warning(f'CDR-H3 too long {cdr3_length}. Removed.')
        return None, None

    # Filter: ensure CDR3 exists
    if cdr3_length == 0:
        logging.warning('No CDR-H3 found in the heavy chain.')
        return None, None

    return data, seq_map


def _label_light_chain_cdr(data, seq_map, max_cdr3_length=30):
    if data is None or seq_map is None:
        return data, seq_map
    cdr_flag = torch.zeros_like(data['aa'])
    for position, idx in seq_map.items():
        resseq = position[1]
        cdr_type = constants.ChothiaCDRRange.to_cdr('L', resseq)
        if cdr_type is not None:
            cdr_flag[idx] = cdr_type
    data['cdr_flag'] = cdr_flag

    data['L1_seq'] = _aa_tensor_to_sequence( data['aa'][cdr_flag == constants.CDR.L1] )
    data['L2_seq'] = _aa_tensor_to_sequence( data['aa'][cdr_flag == constants.CDR.L2] )
    data['L3_seq'] = _aa_tensor_to_sequence( data['aa'][cdr_flag == constants.CDR.L3] )

    cdr3_length = (cdr_flag == constants.CDR.L3).sum().item()
    # Remove too long CDR3
    if cdr3_length > max_cdr3_length:
        cdr_flag[cdr_flag == constants.CDR.L3] = 0
        logging.warning(f'CDR-L3 too long {cdr3_length}. Removed.')
        return None, None

    # Ensure CDR3 exists
    if cdr3_length == 0:
        logging.warning('No CDRs found in the light chain.')
        return None, None

    return data, seq_map


class SAbDabDataset(Dataset):

    MAP_SIZE = 32 * (1024 * 1024 * 1024)  # 32GB

    def __init__(
        self,
        chothia_dir='./data/all_structures/chothia',
        processed_dir='./data/processed',
        split='train',
        split_seed=2022,
        transform=None,
        reset=False,
        confidence_path=None,  # 新增参数
    ):
        super().__init__()
        self.chothia_dir = chothia_dir  # 直接指定 PDB 文件所在路径
        if not os.path.exists(chothia_dir):
            raise FileNotFoundError(
                f"SAbDab structures not found in {chothia_dir}. "
                "Please ensure your processed PDB files are in this directory."
            )

        self.processed_dir = processed_dir
        os.makedirs(processed_dir, exist_ok=True)

        # 加载所有 PDB 文件
        self.pdb_files = [
            f for f in os.listdir(chothia_dir) if f.endswith('.pdb')
        ]

        # 初始化 LMDB 数据库和相关内容
        self.db_conn = None
        self.db_ids = None
        self._load_structures(reset)

        # 数据集划分
        self.ids_in_split = None
        self._load_split(split, split_seed)

        self.transform = transform
        self.confidence_map = {}
        if confidence_path is not None and os.path.exists(confidence_path):
            logging.info(f"Loading confidence weights from {confidence_path}")
            if confidence_path.endswith('.json'):
                with open(confidence_path, 'r') as f:
                    self.confidence_map = json.load(f)
            elif confidence_path.endswith('.csv'):
                with open(confidence_path, 'r') as f:
                    reader = csv.reader(f)
                    for row in reader:
                        if len(row) >= 2:
                            # 假设格式为: id, score
                            try:
                                self.confidence_map[row[0]] = float(row[1])
                            except ValueError:
                                pass
            else:
                logging.warning(f"Unknown confidence file format: {confidence_path}")

    def _load_structures(self, reset):
        """加载或预处理 PDB 文件"""
        if not os.path.exists(self._structure_cache_path) or reset:
            if os.path.exists(self._structure_cache_path):
                os.unlink(self._structure_cache_path)
            self._preprocess_structures()

        # 加载 LMDB 数据库中的 ID
        with open(self._structure_cache_path + '-ids', 'rb') as f:
            self.db_ids = pickle.load(f)

    @property
    def _structure_cache_path(self):
        """LMDB 数据库路径"""
        return os.path.join(self.processed_dir, 'structures.lmdb')

    def _preprocess_structures(self):
        """解析 PDB 文件并生成 LMDB 数据库"""
        tasks = []
        for pdb_file in self.pdb_files:
            pdb_path = os.path.join(self.chothia_dir, pdb_file)
            pdb_id = pdb_file.replace('.pdb', '')  # 去掉文件后缀，作为 ID
            tasks.append({
                'id': pdb_id,
                'pdb_path': pdb_path,
                'H_chain': 'H',
                'L_chain': 'L',
                'A_chain': 'A',
            })

        # 并行处理 PDB 文件
        data_list = joblib.Parallel(
            n_jobs=max(joblib.cpu_count() // 2, 1),
        )(
            joblib.delayed(preprocess_pdb_file)(task)
            for task in tqdm(tasks, dynamic_ncols=True, desc='Preprocess')
        )

        # 写入 LMDB 数据库
        db_conn = lmdb.open(
            self._structure_cache_path,
            map_size=self.MAP_SIZE,
            create=True,
            subdir=False,
            readonly=False,
        )
        ids = []
        with db_conn.begin(write=True, buffers=True) as txn:
            for data in tqdm(data_list, dynamic_ncols=True, desc='Write to LMDB'):
                if data is None:
                    continue
                ids.append(data['id'])
                txn.put(data['id'].encode('utf-8'), pickle.dumps(data))

        # 保存 ID 列表
        with open(self._structure_cache_path + '-ids', 'wb') as f:
            pickle.dump(ids, f)

    def _load_split(self, split, split_seed):
        """将数据集划分为训练集、验证集、测试集"""
        assert split in ('train', 'val', 'test')
        random.Random(split_seed).shuffle(self.db_ids)  # 打乱 ID 顺序

        # 简单分割数据集
        split_ratio = len(self.db_ids) // 10  # 20% 测试，20% 验证，60% 训练
        if split == 'test':
            self.ids_in_split = self.db_ids[:split_ratio]
        elif split == 'val':#self.ids_in_split = self.db_ids[:split_ratio] self.db_ids[split_ratio:2 * split_ratio]
            self.ids_in_split = self.db_ids[:split_ratio]
        else:  # train self.ids_in_split = self.db_ids[split_ratio:] self.ids_in_split = self.db_ids[2 * split_ratio:]
            self.ids_in_split = self.db_ids[split_ratio:]

    def _connect_db(self):
        """连接 LMDB 数据库"""
        if self.db_conn is not None:
            return
        self.db_conn = lmdb.open(
            self._structure_cache_path,
            map_size=self.MAP_SIZE,
            create=False,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
        )

    def get_structure(self, id):
        """从 LMDB 数据库获取解析后的结构数据"""
        self._connect_db()
        with self.db_conn.begin() as txn:
            return pickle.loads(txn.get(id.encode('utf-8')))

    def __len__(self):
        """返回当前划分的数据集大小"""
        return len(self.ids_in_split)

    def __getitem__(self, index):
        """获取数据集中的一个样本"""
        id = self.ids_in_split[index]
        data = self.get_structure(id)
        if self.transform is not None:
            data = self.transform(data)
        conf_value = self.confidence_map.get(id, 1.0)
        data['confidence'] = torch.tensor([conf_value], dtype=torch.float)
        return data


def preprocess_pdb_file(task):
    """解析单个 PDB 文件"""
    pdb_path = task['pdb_path']
    pdb_id = task['id']
    parser = PDB.PDBParser(QUIET=True)

    parsed = {
        'id': pdb_id,
        'heavy': None,
        'heavy_seqmap': None,
        'light': None,
        'light_seqmap': None,
        'antigen': None,
        'antigen_seqmap': None,
    }

    try:
        model = parser.get_structure(pdb_id, pdb_path)[0]  # 获取模型
        # 解析重链
        parsed['heavy'], parsed['heavy_seqmap'] = _label_heavy_chain_cdr(
            *parsers.parse_biopython_structure(model[task['H_chain']])
        )
        # 解析轻链
        parsed['light'], parsed['light_seqmap'] = _label_light_chain_cdr(
            *parsers.parse_biopython_structure(model[task['L_chain']])
        )
        # 解析抗原链
        parsed['antigen'], parsed['antigen_seqmap'] = parsers.parse_biopython_structure(
            model[task['A_chain']]
        )

    except (PDBExceptions.PDBConstructionException, parsers.ParsingException, KeyError, ValueError) as e:
        logging.warning(f"[{pdb_id}] {e.__class__.__name__}: {str(e)}")
        return None

    return parsed


# 如果需要注册数据集

@register_dataset('sabdab')
def get_sabdab_dataset(cfg, transform):
    return SAbDabDataset(
        #summary_path=cfg.summary_path,
        chothia_dir=cfg.chothia_dir,
        processed_dir=cfg.processed_dir,
        split=cfg.split,
        split_seed=cfg.get('split_seed', 2022),
        transform=transform,
        confidence_path=cfg.get('confidence_path', None), # 从配置中读取
    
    )


if __name__ == '__main__':
    import argparse

    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description="Process Chothia-formatted PDB files into a dataset")

    # 必要参数
    parser.add_argument('--chothia_dir', type=str, required=True,
                        help="Directory containing Chothia-formatted PDB files (with H, L, and A chains)")
    parser.add_argument('--processed_dir', type=str, default='./data/processed',
                        help="Directory to store the processed LMDB database")

    # 可选参数
    parser.add_argument('--split', type=str, choices=['train', 'val', 'test'], default='train',
                        help="Which dataset split to use: train, val, or test")
    parser.add_argument('--split_seed', type=int, default=2022,
                        help="Random seed for dataset splitting (default: 2022)")
    parser.add_argument('--reset', action='store_true', default=False,
                        help="If set, reset and reprocess the PDB files")
    parser.add_argument('--verbose', action='store_true', default=False,
                        help="Enable verbose logging")

    # 解析命令行参数
    args = parser.parse_args()

    # 配置日志
    logging_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=logging_level, format='[%(levelname)s] %(message)s')

    # 用户确认是否重置数据
    if args.reset:
        sure = input(
            'Are you sure you want to reset and reprocess the PDB files? This will overwrite existing data. (y/n): ')
        if sure.lower() != 'y':
            logging.info('Reset canceled. Exiting...')
            exit()

    # 初始化数据集
    logging.info("Initializing dataset...")
    dataset = SAbDabDataset(
        chothia_dir=args.chothia_dir,
        processed_dir=args.processed_dir,
        split=args.split,
        split_seed=args.split_seed,
        reset=args.reset
    )

    # 打印数据集信息
    logging.info(f"Dataset split: {args.split}")
    logging.info(f"Total samples in the split: {len(dataset)}")

    # 打印一个示例
    if len(dataset) > 0:
        logging.info("Showing the first sample from the dataset:")
        first_sample = dataset[0]
        print(first_sample)
    else:
        logging.warning("The dataset is empty! Please check your PDB files and directory structure.")

