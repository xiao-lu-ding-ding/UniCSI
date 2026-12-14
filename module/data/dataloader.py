import json
import os
import torch
import torch.utils.data as torch_data
from core.registries import UTILS, build_utils
import random
from module.data.data_utils import BaseDataUtils
from copy import deepcopy

'''
也改成预加载的形式了
'''
@UTILS.register_module("common_dataset")
class CommonCsiDataSet(torch_data.Dataset):
    def __init__(self, data_list, data_path, chosen_antenna_idx):
        self.data_list = data_list
        self.data_len = len(self.data_list)
        self.data_path = data_path
        self.chosen_antenna_idx = chosen_antenna_idx

    def __len__(self):
        return self.data_len

    def __getitem__(self, index):  # fetch a sample from a given key
        # 一次性应该加载六个。。。 这个应该在加载的时候生成label。。。比较合适好像  擦，好像应该是应该做分类的时候再拼接。。。
        file_name, label = self.data_list[index]
        data = torch.load(os.path.join(self.data_path, file_name), weights_only=True)  # [antenna, seq_len, dimension]
        data = data[self.chosen_antenna_idx, :, :]
        # 返回样本的唯一标识（文件名）和dataset索引，用于后续centroids的对应
        label = torch.tensor(label, dtype=torch.long)

        return data, label, index

'''
旧版的写得太全了，新版的还是拆分成加载单个loader，其余的交给外面调用
修改，这里只根据传递的构建好的dataset 构建loader
直接交给transformers吧
'''
@UTILS.register_module("DataLoader")
class DataLoader:
    def __init__(self, dataset_config, _type, separated_file_path, data_path, batch_size, num_workers, remove_or_fill_last_batch=0
                 , shuffle=False, world_size=1, chosen_antenna_set=None, standlization=True):
        self._type = _type
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.remove_or_fill_last_batch = remove_or_fill_last_batch
        self.shuffle = shuffle
        self.world_size = world_size
        self.count = -1

        data_utils = BaseDataUtils(separated_file_path)
        self.group_num = data_utils.dataset_info['max_turn']

        if _type == "train":
            files: list = data_utils.get_train_list()
        elif _type == "test":
            files: list = data_utils.get_test_list()

        self.all_datasets = []  # 训练和验证集
        for fs in files:  # 先只管训练和验证，测试集不考虑
            tmp = []
            train_dataset_config = deepcopy(dataset_config)
            train_dataset_config['data_list'] = fs[0]
            train_dataset_config['data_path'] = data_path
            train_dataset_config['chosen_antenna_idx'] = chosen_antenna_set
            train_dataset = build_utils(train_dataset_config)
            if standlization:
                train_dataset.preprocessing()
            tmp.append(train_dataset)

            val_dataset_config = deepcopy(dataset_config)
            val_dataset_config['data_list'] = fs[1]
            val_dataset_config['data_path'] = data_path
            val_dataset_config['chosen_antenna_idx'] = chosen_antenna_set
            val_dataset = build_utils(val_dataset_config)
            if standlization:
                val_dataset.preprocessing(train_dataset.mean, train_dataset.std)
            tmp.append(val_dataset)
            self.all_datasets.append(tmp)


        # dataset_info = json.load(open(os.path.join(separated_file_path, "dataset_info.json"), 'r', encoding='utf-8'))
        # self.group_num = dataset_info['max_turn']
        # self.all_datasets = []
        # for i in range(self.group_num):  # 成组的添加进来
        #     tmp = []
        #     if _type == "train":
        #         train_list = self.read_list_from_file(os.path.join(separated_file_path, "train_"+str(i)+".txt"))
        #         val_list = self.read_list_from_file(os.path.join(separated_file_path, "val_"+str(i)+".txt"))
        #         tmp.append(CsiDataSet(train_list, data_path, chosen_antenna_idx=chosen_antenna_set))
        #         tmp.append(CsiDataSet(val_list, data_path, chosen_antenna_idx=chosen_antenna_set))
        #     elif _type == "test":
        #         test_list = self.read_list_from_file(os.path.join(separated_file_path, "test_"+str(i)+".txt"))
        #         tmp.append(CsiDataSet(test_list, data_path, chosen_antenna_idx=chosen_antenna_set))
        #     self.all_datasets.append(tmp)  # 训练时就两个，一个训练，一个验证，测试时就一个


    # def read_list_from_file(self, file_path):  # 加载
    #     result_list = []
    #     with open(file_path, 'r', encoding='utf-8') as f:
    #         for line in f:
    #             # 去除行尾的换行符
    #             item = line.strip()
    #             item = item.split(',')
    #             if len(item) == 2:  # 附带了label, 那就覆盖文件中的label（如果有的话）
    #                 result_list.append((item[0], torch.tensor(int(item[1]), dtype=torch.long)))
    #             else:
    #                 result_list.append(item[0])
    #     return result_list


    def make_perfect_batch(self, data_set, batch_size, remove_or_fill_last_batch):
        if remove_or_fill_last_batch == 1:
            data_set = torch_data.Subset(data_set, range(0, batch_size * (len(data_set) // batch_size)))
        else:
            # 随机挑选几个出来
            supplement = [random.randint(0, len(data_set) - 1) for _ in
                        range(batch_size - (len(data_set) % batch_size))]
            subset = torch_data.Subset(data_set, supplement)
            data_set = torch_data.ConcatDataset([data_set, subset])  # 拼接
        return data_set


    def __iter__(self):
        return self

    def __next__(self):
        self.count += 1

        if self.count == self.group_num:  # 其他情况都基本5
            raise StopIteration

        datasets = self.all_datasets[self.count]
        fill_bs = self.batch_size * self.world_size
        result_datasets = []
        for dataset in datasets:
            dataset = self.make_perfect_batch(dataset, fill_bs, self.remove_or_fill_last_batch)
            if self.world_size > 1:
                sampler = torch.utils.data.distributed.DistributedSampler(dataset)
                loader = MultiEpochsDataLoader(dataset, batch_size=self.batch_size, shuffle=self.shuffle,
                                                num_workers=self.num_workers, sampler=sampler)
            else:
                loader = MultiEpochsDataLoader(dataset, batch_size=self.batch_size, shuffle=self.shuffle,
                                                num_workers=self.num_workers)
            result_datasets.append(loader)

        if self._type == "train":
            return result_datasets[0], result_datasets[1]  # 训练和验证集
        elif self._type == "test":
            return result_datasets[0]


class MultiEpochsDataLoader(torch.utils.data.DataLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._DataLoader__initialized = False
        self.batch_sampler = _RepeatSampler(self.batch_sampler)
        self._DataLoader__initialized = True
        self.iterator = super().__iter__()

    def __len__(self):
        return len(self.batch_sampler.sampler)

    def __iter__(self):
        for _ in range(len(self)):
            yield next(self.iterator)

class _RepeatSampler(object):
    """无限重复采样器"""
    def __init__(self, sampler):
        self.sampler = sampler
    def __iter__(self):
        while True:
            yield from iter(self.sampler)
