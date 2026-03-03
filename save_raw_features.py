import os
import subprocess

# 기준이 되는 상위 디렉토리 경로
base_dir = '/nfs_shared/sign_language/comparison/raw_aihub_dataset/frames'

# 결과를 저장할 경로
path_to_save = '/nfs_shared/sign_language/for_metric/raw_features'

# base_dir 내의 모든 하위 디렉토리를 순회
for root, dirs, files in os.walk(base_dir):
    for dir_name in dirs:
        dir_path = os.path.join(root, dir_name)
        save_path = os.path.join(path_to_save, dir_name[:-3]+"npz")
        # subprocess를 사용하여 명령 실행
        command = ['python', '-m', 'pytorch_fid', '--save-stats', dir_path, save_path]
        try:
            subprocess.run(command, check=True)
            print(f'Successfully processed {dir_path}')
        except subprocess.CalledProcessError as e:
            print(f'Error processing {dir_path}: {e}')