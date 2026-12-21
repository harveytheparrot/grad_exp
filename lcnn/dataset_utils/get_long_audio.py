# import os
# import librosa


# dataset_path = '/home/yzy/data/dataset/HAD_silence/test'
# save_path = '/home/yzy/data/dataset/HAD_processed/HAD_test_short4'
# if not os.path.exists(save_path):
#     print('Making dir...')
#     os.makedirs(save_path)

# file_list = os.listdir(dataset_path)

# count_short = 0
# for filename in file_list:
#     duration = librosa.get_duration(filename='{}/{}'.format(dataset_path,filename))
#     print('dur:',duration)
#     if duration <= 4: 
#         count_short += 1
#         print('Adding short audio...')
#         cmd = 'cp {}/{} {}/{}'.format(dataset_path, filename, save_path ,filename)
#         os.system(cmd)
# print(count_short)
import os
import librosa
from tqdm import tqdm

dataset_path = '/home/yzy/data/dataset/HAD_silence/test'
save_path = '/home/yzy/data/dataset/HAD_processed/HAD_test_short4'

if not os.path.exists(save_path):
    print('Making dir...')
    os.makedirs(save_path)

file_list = os.listdir(dataset_path)

count_short = 0
# 添加进度条
for filename in tqdm(file_list, desc="Processing files"):
    file_path = f'{dataset_path}/{filename}'
    try:
        duration = librosa.get_duration(filename=file_path)
        if duration <= 4: 
            count_short += 1
            cmd = f'cp {file_path} {save_path}/{filename}'
            os.system(cmd)
    except Exception as e:
        print(f"Error processing {filename}: {e}")

print(f"Number of short audio files: {count_short}")