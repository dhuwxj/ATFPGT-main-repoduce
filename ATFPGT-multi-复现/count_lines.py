# 统计日志文件中特定关键词的出现次数
with open('log/ALL_clas_train.log', 'r', encoding='utf-8') as f:
    content = f.read()
    
print("train_loss 出现次数:", content.count('train_loss'))
print("valid_loss 出现次数:", content.count('valid_loss'))
print("bs_valid_auc 出现次数:", content.count('bs_valid_auc'))
print("rt_valid_auc 出现次数:", content.count('rt_valid_auc'))
print("fhm_valid_auc 出现次数:", content.count('fhm_valid_auc'))