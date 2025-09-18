import numpy as np
import os
import mindspore.dataset as ds
import mindspore.dataset.vision as vision
import mindspore.dataset.transforms as transforms
from mindspore.dataset.vision import Inter
from mindspore import dtype as mstype
from mindspore.train import Model
from mindvision.engine.callback import ValAccMonitor
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
import matplotlib.pyplot as plt
from mindspore import Tensor
from mindspore import load_checkpoint, load_param_into_net
from typing import Type, Union, List, Optional
from mindvision.classification.models.blocks import ConvNormActivation
from mindspore import nn
from mindvision.classification.models.classifiers import BaseClassifier
from mindvision.classification.models.head import DenseHead
from mindvision.classification.models.neck import GlobalAvgPooling
from mindvision.classification.utils.model_urls import model_urls
from mindvision.utils.load_pretrained_model import LoadPretrainedModel
from mindspore import load_checkpoint, load_param_into_net

data_dir = "/home/maoluois/mindspore/resnet/resnet_dataset"
local_pretrained_path = '/home/maoluois/mindspore/resnet/LoadPretrainedModel/resnet50_224.ckpt'  # 修改为您的模型路径

def create_custom_dataset(data_path, split, batch_size=32, image_size=224):
    """
    创建自定义数据集
    """
    dataset_path = os.path.join(data_path, split)
    dataset = ds.ImageFolderDataset(dataset_dir=dataset_path, shuffle=(split == "train"))

    if split == "train":
        ops = [
            vision.Decode(),
            vision.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(3/4, 4/3), interpolation=Inter.BICUBIC),
            vision.RandomHorizontalFlip(prob=0.5),
            vision.RandomColorAdjust(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    else:
        ops = [
            vision.Decode(),
            vision.Resize(256, interpolation=Inter.BICUBIC),
            vision.CenterCrop(image_size),
        ]
    common = [
        vision.Rescale(1.0/255.0, 0.0),
        # ImageNet 统计值，匹配 ResNet50 预训练
        vision.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        vision.HWC2CHW(),
    ]
    dataset = dataset.map(operations=ops + common, input_columns="image", num_parallel_workers=8)
    dataset = dataset.map(operations=transforms.TypeCast(mstype.int32), input_columns="label", num_parallel_workers=8)
    dataset = dataset.batch(batch_size, drop_remainder=True)
    return dataset

def get_idx_to_class(data_path):
    train_dir = os.path.join(data_path, 'train')
    classes = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])
    return {i: name for i, name in enumerate(classes)}

class ResidualBlockBase(nn.Cell):
    expansion: int = 1  # 最后一个卷积核数量与第一个卷积核数量相等

    def __init__(self, in_channel: int, out_channel: int,
                 stride: int = 1, norm: Optional[nn.Cell] = None,
                 down_sample: Optional[nn.Cell] = None) -> None:
        super(ResidualBlockBase, self).__init__()
        if not norm:
            norm = nn.BatchNorm2d

        self.conv1 = ConvNormActivation(in_channel, out_channel,
                                        kernel_size=3, stride=stride, norm=norm)
        self.conv2 = ConvNormActivation(out_channel, out_channel,
                                        kernel_size=3, norm=norm, activation=None)
        self.relu = nn.ReLU()
        self.down_sample = down_sample

    def construct(self, x):
        """ResidualBlockBase construct."""
        identity = x  # shortcuts分支

        out = self.conv1(x)  # 主分支第一层：3*3卷积层
        out = self.conv2(out)  # 主分支第二层：3*3卷积层

        if self.down_sample:
            identity = self.down_sample(x)
        out += identity  # 输出为主分支与shortcuts之和
        out = self.relu(out)

        return out

class ResidualBlock(nn.Cell):
    expansion = 4  # 最后一个卷积核的数量是第一个卷积核数量的4倍

    def __init__(self, in_channel: int, out_channel: int,
                 stride: int = 1, norm: Optional[nn.Cell] = None,
                 down_sample: Optional[nn.Cell] = None) -> None:
        super(ResidualBlock, self).__init__()
        if not norm:
            norm = nn.BatchNorm2d

        self.conv1 = ConvNormActivation(in_channel, out_channel,
                                        kernel_size=1, norm=norm)
        self.conv2 = ConvNormActivation(out_channel, out_channel,
                                        kernel_size=3, stride=stride, norm=norm)
        self.conv3 = ConvNormActivation(out_channel, out_channel * self.expansion,
                                        kernel_size=1, norm=norm, activation=None)
        self.relu = nn.ReLU()
        self.down_sample = down_sample

    def construct(self, x):
        identity = x  # shortscuts分支

        out = self.conv1(x)  # 主分支第一层：1*1卷积层
        out = self.conv2(out)  # 主分支第二层：3*3卷积层
        out = self.conv3(out)  # 主分支第三层：1*1卷积层

        if self.down_sample:
            identity = self.down_sample(x)

        out += identity  # 输出为主分支与shortcuts之和
        out = self.relu(out)

        return out

def make_layer(last_out_channel, block: Type[Union[ResidualBlockBase, ResidualBlock]],
               channel: int, block_nums: int, stride: int = 1):
    down_sample = None  # shortcuts分支

    if stride != 1 or last_out_channel != channel * block.expansion:
        down_sample = ConvNormActivation(last_out_channel, channel * block.expansion,
                                         kernel_size=1, stride=stride, norm=nn.BatchNorm2d, activation=None)

    layers = []
    layers.append(block(last_out_channel, channel, stride=stride, down_sample=down_sample, norm=nn.BatchNorm2d))

    in_channel = channel * block.expansion
    # 堆叠残差网络
    for _ in range(1, block_nums):
        layers.append(block(in_channel, channel, norm=nn.BatchNorm2d))

    return nn.SequentialCell(layers)


class ResNet(nn.Cell):
    def __init__(self, block: Type[Union[ResidualBlockBase, ResidualBlock]],
                 layer_nums: List[int], norm: Optional[nn.Cell] = None) -> None:
        super(ResNet, self).__init__()
        if not norm:
            norm = nn.BatchNorm2d
        # 第一个卷积层，输入channel为3（彩色图像），输出channel为64
        self.conv1 = ConvNormActivation(3, 64, kernel_size=7, stride=2, norm=norm)
        # 最大池化层，缩小图片的尺寸
        self.max_pool = nn.MaxPool2d(kernel_size=3, stride=2, pad_mode='same')
        # 各个残差网络结构块定义，
        self.layer1 = make_layer(64, block, 64, layer_nums[0])
        self.layer2 = make_layer(64 * block.expansion, block, 128, layer_nums[1], stride=2)
        self.layer3 = make_layer(128 * block.expansion, block, 256, layer_nums[2], stride=2)
        self.layer4 = make_layer(256 * block.expansion, block, 512, layer_nums[3], stride=2)

    def construct(self, x):
        x = self.conv1(x)
        x = self.max_pool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        return x


def _resnet(arch: str, block: Type[Union[ResidualBlockBase, ResidualBlock]],
            layers: List[int], num_classes: int, pretrained: bool, input_channel: int):
    backbone = ResNet(block, layers)
    neck = GlobalAvgPooling()  # 平均池化层
    head = DenseHead(input_channel=input_channel, num_classes=num_classes)  # 全连接层
    model = BaseClassifier(backbone, neck, head)  # 将backbone层、neck层和head层连接起来

    if pretrained:
        if local_pretrained_path:
            # 从本地加载预训练模型
            try:
                param_dict = load_checkpoint(local_pretrained_path)
                # 过滤掉分类头的参数，只加载主干网络参数
                filtered_param_dict = {}
                for name, param in param_dict.items():
                    if not name.startswith('head.'):  # 排除分类头参数
                        filtered_param_dict[name] = param
                
                load_param_into_net(model, filtered_param_dict, strict_load=False)
                print(f"成功从本地加载预训练模型: {local_pretrained_path}")
            except Exception as e:
                print(f"加载本地预训练模型失败: {e}")
                print("将使用随机初始化参数")
        else:
            # 下载并加载预训练模型（原来的方式）
            LoadPretrainedModel(model, model_urls[arch]).run()

    return model


def resnet50(num_classes: int = 1000, pretrained: bool = False):
    "ResNet50模型"
    return _resnet("resnet50", ResidualBlock, [3, 4, 6, 3], num_classes, pretrained, 2048)

def visualize_model(best_ckpt_path, val_ds):
    num_class = 13
    net = resnet50(num_class)
    # 加载模型参数
    param_dict = load_checkpoint(best_ckpt_path)
    load_param_into_net(net, param_dict)
    model = Model(net)
    # 加载验证集的数据进行验证
    data = next(val_ds.create_dict_iterator())
    images = data["image"].asnumpy()
    labels = data["label"].asnumpy()
    # 预测图像类别
    output = model.predict(Tensor(data['image']))
    pred = np.argmax(output.asnumpy(), axis=1)

    # 显示图像及图像的预测值
    plt.figure()
    for i in range(1, 7):
        plt.subplot(2, 3, i)
        # 若预测正确，显示为蓝色；若预测错误，显示为红色
        color = 'blue' if pred[i - 1] == labels[i - 1] else 'red'
        pred_name = idx_to_class.get(int(pred[i - 1]), str(int(pred[i - 1])))
        plt.title(f'predict:{pred_name}', color=color)
        picture_show = np.transpose(images[i - 1], (1, 2, 0))
        mean = np.array([0.4914, 0.4822, 0.4465])
        std = np.array([0.2023, 0.1994, 0.2010])
        picture_show = std * picture_show + mean
        picture_show = np.clip(picture_show, 0, 1)
        plt.imshow(picture_show)
        plt.axis('off')

    plt.show()

if __name__ == "__main__":

    # 在您的训练代码中使用
    data_dir = "./resnet_dataset"
    # 建议 batch_size 提升到 32（显存允许的话），并将 image_size=224
    ds_train = create_custom_dataset(data_dir, 'train', batch_size=32, image_size=224)
    ds_val   = create_custom_dataset(data_dir, 'test',  batch_size=32, image_size=224)
    step_size = ds_train.get_dataset_size()

    # 用于可视化的类别索引到名称映射
    idx_to_class = get_idx_to_class(data_dir)

    # 定义ResNet50网络
    network = resnet50(pretrained=True)

    # 全连接层输入层的大小
    in_channel = network.head.dense.in_channels
    head = DenseHead(input_channel=in_channel, num_classes=13)
    # 重置全连接层
    network.head = head
    # 设置学习率
    num_epochs = 50
    lr = nn.cosine_decay_lr(min_lr=0.00001, max_lr=0.001, total_step=step_size * num_epochs,
                            step_per_epoch=step_size, decay_epoch=num_epochs)
    # 定义优化器和损失函数
    opt = nn.Momentum(params=network.trainable_params(), learning_rate=lr, momentum=0.9)
    loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    # 实例化模型
    model = Model(network, loss, opt, metrics={"Accuracy": nn.Accuracy()})

    ck_cfg = CheckpointConfig(
        save_checkpoint_steps=step_size,   # 每个 epoch 存一次
        keep_checkpoint_max=0              # 0 表示不删除，保留全部（注意磁盘占用）
    )
    ck_cb = ModelCheckpoint(prefix="resnet50_epoch", directory="./run", config=ck_cfg)

    # 模型训练
    model.train(
        num_epochs,
        ds_train,
        callbacks=[
            ValAccMonitor(model, ds_val, num_epochs),  # 继续保存 best.ckpt
            ck_cb,
            LossMonitor(per_print_times=step_size),    # 每个 epoch 打印一次平均 loss
            TimeMonitor(data_size=step_size)
        ]
    )

    # 使用测试数据集进行验证
    visualize_model('best.ckpt', ds_val)


