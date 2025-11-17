# Copyright 2020 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""
network config setting, will be used in train.py
"""

from easydict import EasyDict as edict

mnist_cfg = edict({
    'num_classes': 10,              # 分类的类别数，这里是10类（对应MNIST的数字0-9）
    'lr': 0.01,                     # 学习率，控制模型参数更新的步长
    'momentum': 0.9,                # 动量参数，用于加速SGD收敛
    'epoch_size': 10,               # 训练的总轮数（epoch）
    'batch_size': 32,               # 每个批次训练的样本数
    'buffer_size': 1000,            # 数据集shuffle时的缓冲区大小
    'image_height': 32,             # 输入图片的高度（像素）
    'image_width': 32,              # 输入图片的宽度（像素）
    'save_checkpoint_steps': 1875,  # 每训练多少步保存一次模型参数
    'keep_checkpoint_max': 10,      # 最多保存多少个最近的模型参数文件
})
