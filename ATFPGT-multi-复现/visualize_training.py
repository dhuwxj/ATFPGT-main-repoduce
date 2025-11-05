import re
import matplotlib.pyplot as plt
import numpy as np
import os

def parse_log_file(log_file_path):
    """
    解析训练日志文件，提取训练和验证指标（使用全部五折交叉验证数据的平均值）
    """
    # 存储每折数据的列表
    folds_data = []
    
    # 读取日志文件
    with open(log_file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    epoch_pattern = re.compile(r'Epoch: (\d+)')
    train_loss_pattern = re.compile(r'train_loss: ([\d.]+)')
    valid_loss_pattern = re.compile(r'valid_loss: ([\d.]+)')
    
    bs_pattern = re.compile(r'bs_valid_auc: ([\d.]+) bs_valid_acc: ([\d.]+) bs_valid_re: ([\d.]+) bs_valid_pre: ([\d.]+)')
    rt_pattern = re.compile(r'rt_valid_auc: ([\d.]+) rt_valid_acc: ([\d.]+) rt_valid_re: ([\d.]+) rt_valid_pre: ([\d.]+)')
    fhm_pattern = re.compile(r'fhm_valid_auc: ([\d.]+) fhm_valid_acc: ([\d.]+) fhm_valid_re: ([\d.]+) fhm_valid_pre: ([\d.]+)')
    shm_pattern = re.compile(r'fhm_valid_auc: ([\d.]+) shm_valid_acc: ([\d.]+) shm_valid_re: ([\d.]+) shm_valid_pre: ([\d.]+)')
    
    # 提取所有折的数据
    current_fold_data = None
    current_fold = -1
    
    for line in lines:
        # 检查是否开始新的一折
        if "Fold:" in line:
            # 如果已经有当前折的数据，保存它
            if current_fold_data is not None and current_fold >= 0:
                folds_data.append(current_fold_data)
            
            # 开始新的折
            current_fold += 1
            current_fold_data = {
                'fold': current_fold,
                'epochs': [],
                'train_loss': [],
                'valid_loss': [],
                'bs': {'auc': [], 'acc': [], 'pre': [], 'rec': []},
                'rt': {'auc': [], 'acc': [], 'pre': [], 'rec': []},
                'fhm': {'auc': [], 'acc': [], 'pre': [], 'rec': []},
                'shm': {'auc': [], 'acc': [], 'pre': [], 'rec': []}
            }
            continue
            
        # 如果还没有开始任何折，跳过
        if current_fold_data is None:
            continue
        
        # 查找epoch
        epoch_match = epoch_pattern.search(line)
        if epoch_match:
            current_epoch = int(epoch_match.group(1))
            # 只在当前epoch尚未添加时添加
            if current_epoch not in current_fold_data['epochs']:
                current_fold_data['epochs'].append(current_epoch)
        
        # 查找训练损失
        train_loss_match = train_loss_pattern.search(line)
        if train_loss_match and len(current_fold_data['train_loss']) < len(current_fold_data['epochs']):
            current_fold_data['train_loss'].append(float(train_loss_match.group(1)))
        
        # 查找验证损失
        valid_loss_match = valid_loss_pattern.search(line)
        if valid_loss_match and len(current_fold_data['valid_loss']) < len(current_fold_data['epochs']):
            current_fold_data['valid_loss'].append(float(valid_loss_match.group(1)))
        
        # 查找BS任务指标
        bs_match = bs_pattern.search(line)
        if bs_match and len(current_fold_data['bs']['auc']) < len(current_fold_data['epochs']):
            current_fold_data['bs']['auc'].append(float(bs_match.group(1)))
            current_fold_data['bs']['acc'].append(float(bs_match.group(2)))
            current_fold_data['bs']['rec'].append(float(bs_match.group(3)))
            current_fold_data['bs']['pre'].append(float(bs_match.group(4)))
        
        # 查找RT任务指标
        rt_match = rt_pattern.search(line)
        if rt_match and len(current_fold_data['rt']['auc']) < len(current_fold_data['epochs']):
            current_fold_data['rt']['auc'].append(float(rt_match.group(1)))
            current_fold_data['rt']['acc'].append(float(rt_match.group(2)))
            current_fold_data['rt']['rec'].append(float(rt_match.group(3)))
            current_fold_data['rt']['pre'].append(float(rt_match.group(4)))
        
        # 查找FHM任务指标
        fhm_match = fhm_pattern.search(line)
        if fhm_match and len(current_fold_data['fhm']['auc']) < len(current_fold_data['epochs']):
            current_fold_data['fhm']['auc'].append(float(fhm_match.group(1)))
            current_fold_data['fhm']['acc'].append(float(fhm_match.group(2)))
            current_fold_data['fhm']['rec'].append(float(fhm_match.group(3)))
            current_fold_data['fhm']['pre'].append(float(fhm_match.group(4)))
        
        # 查找SHM任务指标
        shm_match = shm_pattern.search(line)
        if shm_match and len(current_fold_data['shm']['auc']) < len(current_fold_data['epochs']):
            current_fold_data['shm']['auc'].append(float(shm_match.group(1)))
            current_fold_data['shm']['acc'].append(float(shm_match.group(2)))
            current_fold_data['shm']['rec'].append(float(shm_match.group(3)))
            current_fold_data['shm']['pre'].append(float(shm_match.group(4)))
    
    # 保存最后一折的数据
    if current_fold_data is not None and current_fold >= 0:
        folds_data.append(current_fold_data)
    
    print(f"总共解析了 {len(folds_data)} 折数据")
    for i, fold_data in enumerate(folds_data):
        print(f"第 {i} 折数据长度: {len(fold_data['epochs'])} epochs")
    
    # 合并所有折的数据，计算平均值
    if not folds_data:
        return None
    
    # 确定最小的epoch数（确保所有折都有对应数据）
    min_epochs = min(len(fold['epochs']) for fold in folds_data)
    
    # 创建合并后的数据结构
    merged_data = {
        'epochs': list(range(1, min_epochs + 1)),
        'train_loss': [],
        'valid_loss': [],
        'bs': {'auc': [], 'acc': [], 'pre': [], 'rec': []},
        'rt': {'auc': [], 'acc': [], 'pre': [], 'rec': []},
        'fhm': {'auc': [], 'acc': [], 'pre': [], 'rec': []},
        'shm': {'auc': [], 'acc': [], 'pre': [], 'rec': []}
    }
    
    # 对每个epoch计算各折的平均值
    for epoch_idx in range(min_epochs):
        # 收集当前epoch的所有折的数据
        train_losses = [fold['train_loss'][epoch_idx] for fold in folds_data if epoch_idx < len(fold['train_loss'])]
        valid_losses = [fold['valid_loss'][epoch_idx] for fold in folds_data if epoch_idx < len(fold['valid_loss'])]
        
        # 计算平均值
        if train_losses:
            merged_data['train_loss'].append(np.mean(train_losses))
        if valid_losses:
            merged_data['valid_loss'].append(np.mean(valid_losses))
        
        # 对每个任务计算平均值
        for task in ['bs', 'rt', 'fhm', 'shm']:
            for metric in ['auc', 'acc', 'pre', 'rec']:
                values = [fold[task][metric][epoch_idx] for fold in folds_data 
                         if epoch_idx < len(fold[task][metric])]
                if values:
                    merged_data[task][metric].append(np.mean(values))
    
    return merged_data

def plot_training_loss(data, save_path=None):
    """
    绘制训练和验证损失曲线
    """
    plt.figure(figsize=(10, 6))
    epochs = data['epochs']
    plt.plot(epochs, data['train_loss'], label='Training Loss', marker='o', markersize=3)
    plt.plot(epochs, data['valid_loss'], label='Validation Loss', marker='s', markersize=3)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss (5-Fold Cross Validation Average)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(os.path.join(save_path, 'training_loss.png'), dpi=300, bbox_inches='tight')
    plt.show()

def plot_task_metrics(data, task_name, task_data, save_path=None):
    """
    绘制单个任务的评估指标
    """
    plt.figure(figsize=(12, 8))
    epochs = data['epochs']
    
    plt.subplot(2, 2, 1)
    plt.plot(epochs, task_data['auc'], marker='o', markersize=3)
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.title(f'{task_name} - AUC')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 2)
    plt.plot(epochs, task_data['acc'], marker='s', markersize=3)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title(f'{task_name} - Accuracy')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 3)
    plt.plot(epochs, task_data['pre'], marker='^', markersize=3)
    plt.xlabel('Epoch')
    plt.ylabel('Precision')
    plt.title(f'{task_name} - Precision')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    plt.plot(epochs, task_data['rec'], marker='d', markersize=3)
    plt.xlabel('Epoch')
    plt.ylabel('Recall')
    plt.title(f'{task_name} - Recall')
    plt.grid(True, alpha=0.3)
    
    plt.suptitle(f'{task_name} Task Metrics (5-Fold Cross Validation Average)')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(os.path.join(save_path, f'{task_name}_metrics.png'), dpi=300, bbox_inches='tight')
    plt.show()

def plot_comparison_metrics(data, metric_name, save_path=None):
    """
    绘制所有任务的同一指标对比
    """
    plt.figure(figsize=(10, 6))
    epochs = data['epochs']
    
    plt.plot(epochs, data['bs'][metric_name], label='BS Task', marker='o', markersize=3)
    plt.plot(epochs, data['rt'][metric_name], label='RT Task', marker='s', markersize=3)
    plt.plot(epochs, data['fhm'][metric_name], label='FHM Task', marker='^', markersize=3)
    plt.plot(epochs, data['shm'][metric_name], label='SHM Task', marker='d', markersize=3)
    
    plt.xlabel('Epoch')
    plt.ylabel(metric_name.upper())
    plt.title(f'Comparison of {metric_name.upper()} across Tasks (5-Fold Cross Validation Average)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(os.path.join(save_path, f'{metric_name}_comparison.png'), dpi=300, bbox_inches='tight')
    plt.show()

def plot_final_performance(data, save_path=None):
    """
    绘制最终性能对比图
    """
    tasks = ['BS', 'RT', 'FHM', 'SHM']
    metrics = ['auc', 'acc', 'pre', 'rec']
    metric_names = ['AUC', 'Accuracy', 'Precision', 'Recall']
    
    # 获取最后一个epoch的指标值
    final_values = {
        'BS': [data['bs'][m][-1] if data['bs'][m] else 0 for m in metrics],
        'RT': [data['rt'][m][-1] if data['rt'][m] else 0 for m in metrics],
        'FHM': [data['fhm'][m][-1] if data['fhm'][m] else 0 for m in metrics],
        'SHM': [data['shm'][m][-1] if data['shm'][m] else 0 for m in metrics]
    }
    
    x = np.arange(len(metrics))
    width = 0.2
    
    plt.figure(figsize=(12, 8))
    
    plt.bar(x - 1.5*width, final_values['BS'], width, label='BS Task')
    plt.bar(x - 0.5*width, final_values['RT'], width, label='RT Task')
    plt.bar(x + 0.5*width, final_values['FHM'], width, label='FHM Task')
    plt.bar(x + 1.5*width, final_values['SHM'], width, label='SHM Task')
    
    plt.xlabel('Metrics')
    plt.ylabel('Score')
    plt.title('Final Performance Comparison Across Tasks (5-Fold Cross Validation Average)')
    plt.xticks(x, metric_names)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)
    
    # 在柱状图上添加数值标签
    for i, metric in enumerate(metrics):
        if final_values['BS'][i] > 0:
            plt.text(i - 1.5*width, final_values['BS'][i] + 0.01, f'{final_values["BS"][i]:.3f}', 
                     ha='center', va='bottom', fontsize=8)
        if final_values['RT'][i] > 0:
            plt.text(i - 0.5*width, final_values['RT'][i] + 0.01, f'{final_values["RT"][i]:.3f}', 
                     ha='center', va='bottom', fontsize=8)
        if final_values['FHM'][i] > 0:
            plt.text(i + 0.5*width, final_values['FHM'][i] + 0.01, f'{final_values["FHM"][i]:.3f}', 
                     ha='center', va='bottom', fontsize=8)
        if final_values['SHM'][i] > 0:
            plt.text(i + 1.5*width, final_values['SHM'][i] + 0.01, f'{final_values["SHM"][i]:.3f}', 
                     ha='center', va='bottom', fontsize=8)
    
    if save_path:
        plt.savefig(os.path.join(save_path, 'final_performance.png'), dpi=300, bbox_inches='tight')
    plt.show()

def main():
    # 创建保存图表的目录
    save_path = 'visualizations'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 解析日志文件
    log_file = 'log/ALL_clas_train.log'
    data = parse_log_file(log_file)
    
    if data is None:
        print("未能解析日志文件")
        return
    
    # 打印数据统计信息以调试
    print("数据统计:")
    print(f"Epochs: {len(data['epochs'])}")
    print(f"Train Loss: {len(data['train_loss'])}")
    print(f"Valid Loss: {len(data['valid_loss'])}")
    print(f"BS AUC: {len(data['bs']['auc'])}")
    print(f"RT AUC: {len(data['rt']['auc'])}")
    print(f"FHM AUC: {len(data['fhm']['auc'])}")
    print(f"SHM AUC: {len(data['shm']['auc'])}")
    
    # 绘制训练和验证损失
    plot_training_loss(data, save_path)
    
    # 绘制各任务指标
    if data['bs']['auc']:
        plot_task_metrics(data, 'BS', data['bs'], save_path)
    if data['rt']['auc']:
        plot_task_metrics(data, 'RT', data['rt'], save_path)
    if data['fhm']['auc']:
        plot_task_metrics(data, 'FHM', data['fhm'], save_path)
    if data['shm']['auc']:
        plot_task_metrics(data, 'SHM', data['shm'], save_path)
    
    # 绘制各任务指标对比
    plot_comparison_metrics(data, 'auc', save_path)
    plot_comparison_metrics(data, 'acc', save_path)
    plot_comparison_metrics(data, 'pre', save_path)
    plot_comparison_metrics(data, 'rec', save_path)
    
    # 绘制最终性能对比
    plot_final_performance(data, save_path)
    
    print(f"所有可视化图表已生成并保存到 '{save_path}' 目录中")

if __name__ == '__main__':
    main()