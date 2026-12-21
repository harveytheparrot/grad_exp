import os


def get_protocols(protocol_path):
    data = {} # 用于存储提取的数据
     # 逐行读取文本文件，并提取第二列和第五列的数据
    with open(protocol_path, "r") as file:
        for line in file:
            columns = line.strip().split() # 使用空格分割每行的数据
            file_name = columns[0]
            details = columns[1] # 获取第二列的文件名称
            label = columns[2]
            data[file_name] = [file_name,details,label]
    return data

###make HAD_test_short4_protocol
audio_path='/home/yzy/data/dataset/HAD_processed/HAD_test_short4'
audio_list=os.listdir(audio_path)
protocol_path='/home/yzy/data/dataset/HAD_silence/labels/HAD_test_label.txt'
data = get_protocols(protocol_path)
save_protocol_path='/home/yzy/data/dataset/HAD_processed/HAD_test_short4_protocol/'
if not os.path.exists(save_protocol_path):
    os.makedirs(save_protocol_path)
for file_name in audio_list:
    with open(save_protocol_path+'HAD_test_label.txt', "a") as fh:
        fh.write("{} {} {}\n".format(data[file_name[:file_name.index(".")]][0],data[file_name[:file_name.index(".")]][1],data[file_name[:file_name.index(".")]][2]))






