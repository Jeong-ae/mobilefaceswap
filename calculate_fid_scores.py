import os
import subprocess
import numpy as np

# 기준이 되는 상위 디렉토리 경로
base_dir = '/nfs_shared/sign_language/comparison/mobilefaceswap/frames'

# 참조 통계 파일 경로
fid_stats_path = '/nfs_shared/sign_language/for_metric/raw_features'

# FID 스코어를 저장할 리스트
fid_scores = []

# base_dir 내의 모든 하위 디렉토리를 순회
for root, dirs, files in os.walk(base_dir):
    for dir_name in dirs:
        dir_path = os.path.join(root, dir_name)
        npz_path = os.path.join(fid_stats_path, dir_name[:-3]+"npz")
        # subprocess를 사용하여 FID 스코어 계산
        command = ['python', '-m', 'pytorch_fid', npz_path, dir_path]
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            # 출력에서 FID 스코어 추출
            output = result.stdout
            fid_line = next((line for line in output.split('\n') if 'FID:' in line), None)
            if fid_line:
                fid_score = float(fid_line.split()[-1])
                fid_scores.append(fid_score)
                print(f'{dir_path} of FID Score: {fid_score}')
            else:
                print(f'Cannot find FID Score from {dir_path}')
        except subprocess.CalledProcessError as e:
            print(f'Error processing {dir_path}: {e}')

# FID 스코어의 평균 계산
if fid_scores:
    average_fid = np.mean(fid_scores)
    print(f'Average FID Score for total directory: {average_fid}')
    np.savetxt('/user/mobilefaceswap.txt', fid_scores, fmt='%.18e', delimiter=' ', 
	newline='n', header='', footer='', comment='#', encoding=None)
else:
    print('Cannot Calculate FID Score')
