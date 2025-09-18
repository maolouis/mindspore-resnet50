import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patches
from mindspore import Tensor
from mindspore import load_checkpoint, load_param_into_net
from mindspore.train import Model
from fish import resnet50, create_custom_dataset, get_idx_to_class

def _softmax_np(logits):
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / np.sum(exp, axis=1, keepdims=True)

def _cam_bbox(net, img_chw, cls_idx, thresh=0.3):
    """
    基于 CAM 的近似框:
    - img_chw: (C,H,W) 归一化后的输入
    - cls_idx: 目标类别索引
    返回: (xmin, ymin, xmax, ymax) 像素坐标
    """
    # 取最后一层卷积特征 (C, Hf, Wf)
    fmap = net.backbone(Tensor(img_chw[None, ...])).asnumpy()[0]  # (C,Hf,Wf)
    C, Hf, Wf = fmap.shape
    H, W = img_chw.shape[1], img_chw.shape[2]

    # 线性分类头权重 (num_classes, C)
    w = net.head.dense.weight.asnumpy()  # (Nc, C)
    cam = np.tensordot(w[int(cls_idx)], fmap, axes=(0, 0))  # (Hf, Wf)

    # ReLU + 归一化
    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / cam.max()

    # 最近邻上采样到输入尺寸（通常 7->224，比例刚好整除）
    scale_h = max(1, H // Hf)
    scale_w = max(1, W // Wf)
    up = np.kron(cam, np.ones((scale_h, scale_w)))
    up = up[:H, :W]

    # 根据阈值找连通区域框
    ys, xs = np.where(up >= thresh)
    if ys.size == 0 or xs.size == 0:
        return 0, 0, W - 1, H - 1
    y1, y2 = int(ys.min()), int(ys.max())
    x1, x2 = int(xs.min()), int(xs.max())
    return x1, y1, x2, y2

def visualize_model(best_ckpt_path, val_ds):
    num_class = 13
    net = resnet50(num_class)
    # 加载模型参数
    param_dict = load_checkpoint(best_ckpt_path)
    load_param_into_net(net, param_dict)
    model = Model(net)

    # 收集每个类别各1张样本
    picked = set()
    imgs, lbs = [], []
    for batch in val_ds.create_dict_iterator():
        b_imgs = batch["image"].asnumpy()   # [B,C,H,W]
        b_labs = batch["label"].asnumpy()   # [B]
        for j in range(len(b_labs)):
            c = int(b_labs[j])
            if c not in picked and c < num_class:
                imgs.append(b_imgs[j])
                lbs.append(c)
                picked.add(c)
                if len(picked) == num_class:
                    break
        if len(picked) == num_class:
            break

    if len(imgs) == 0:
        print("未在验证集中找到样本。")
        return

    # 批量预测（取置信度）
    batch_tensor = Tensor(np.stack(imgs, axis=0))
    logits = model.predict(batch_tensor).asnumpy()        # [N, num_class]
    pred = np.argmax(logits, axis=1)
    probs = _softmax_np(logits)
    # 动态排版并反归一化（按 ImageNet 统计）
    cols = min(4, len(imgs))
    rows = int(np.ceil(len(imgs) / cols))
    plt.figure(figsize=(3 * cols, 3 * rows))
    for i in range(len(imgs)):
        ax = plt.subplot(rows, cols, i + 1)
        color = 'blue' if pred[i] == lbs[i] else 'red'
        # 计算 CAM 框
        x1, y1, x2, y2 = _cam_bbox(net, imgs[i], int(pred[i]), thresh=0.3)
        # 可视化
        picture_show = np.transpose(imgs[i], (1, 2, 0))
        mean = np.array([0.485, 0.456, 0.406])
        std  = np.array([0.229, 0.224, 0.225])
        picture_show = std * picture_show + mean
        picture_show = np.clip(picture_show, 0, 1)
        ax.imshow(picture_show)
        ax.add_patch(patches.Rectangle(
            (x1, y1), x2 - x1 + 1, y2 - y1 + 1,
            fill=False, edgecolor=color, linewidth=2
        ))
        # 标注类别与置信度
        from fish import get_idx_to_class
        # 如果主程序里已构建 idx_to_class，可直接复用
        try:
            from fish import get_idx_to_class
            # 可在 __main__ 中传入 idx_to_class，或这里临时构建
        except:
            pass
        title = f"pred:{int(pred[i])}  conf:{probs[i, pred[i]]:.2f}"
        ax.set_title(title, color=color, fontsize=9)
        ax.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    data_dir = "./resnet_dataset"
    ds_val = create_custom_dataset(data_dir, 'test', batch_size=32, image_size=224)
    idx_to_class = get_idx_to_class(data_dir)
    visualize_model('best_fish.ckpt', ds_val)