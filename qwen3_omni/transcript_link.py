import os
import re

root_dir = '/122090112/Dataset/PDCH/extracted/wav_data'
txt_file_count = 0
token_count = 0
wav_count = 0
out_3_wav = []
out_15000_token = []

for subdir in sorted(os.listdir(root_dir)):
    subdir_path = os.path.join(root_dir, subdir)
    linked_txt = ""
    
    if not os.path.isdir(subdir_path):
        print(f"跳过非目录项: {subdir_path}")
        continue
    print(f"处理目录: {subdir_path}")
    
    wav_files = [f for f in os.listdir(subdir_path) if f.endswith('.wav')]
    wav_count += len(wav_files)
    if len(wav_files)> 3:
        out_3_wav.append(subdir)
    correction_file = [f for f in os.listdir(subdir_path) if f.endswith('correction.txt')]
    correction_file.sort()
    
    for txt_file in correction_file:
        txt_file_count += 1
        txt_path = os.path.join(subdir_path, txt_file)
        with open(txt_path, 'r', encoding='utf-8') as f:
            content = f.read()
            linked_txt += content + "\n"
    token_count += len(linked_txt)
    
    if len(linked_txt) > 15000:
        out_15000_token.append(subdir)
    
    output_dir = os.path.join("/122090112/Dataset/PDCH/extracted/transcript", f"{subdir}_transcript.txt")
    with open(output_dir, 'w', encoding='utf-8') as out_f:
        out_f.write(linked_txt)
    print(f"已处理并保存: {output_dir}")
    
print(f"总共处理了 {txt_file_count} 个文本文件。")
print(f"总共包含 {token_count} 个字符。")
print(f"总共包含 {wav_count} 个音频文件。")
print(f"包含超过3个音频文件的目录有: {out_3_wav}")
print(f"包含超过15000字符的目录有: {out_15000_token}")