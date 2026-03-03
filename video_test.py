
import paddle
import argparse
import cv2
import numpy as np
import os
from models.model import FaceSwap, l2_norm
from models.arcface import IRBlock, ResNet
from utils.align_face import back_matrix, dealign, align_img
from utils.util import paddle2cv, cv2paddle
from utils.prepare_data import LandmarkModel
from tqdm import tqdm
import time

def get_id_emb(id_net, id_img):
    id_img = cv2.resize(id_img, (112, 112))
    id_img = cv2paddle(id_img)
    mean = paddle.to_tensor([[0.485, 0.456, 0.406]]).reshape((1, 3, 1, 1))
    std = paddle.to_tensor([[0.229, 0.224, 0.225]]).reshape((1, 3, 1, 1))
    id_img = (id_img - mean) / std

    id_emb, id_feature = id_net(id_img)
    id_emb = l2_norm(id_emb)

    return id_emb, id_feature


def video_test(args):

    total_latency = 0
    avg_spf = 0

    avg_unet = 0
    avg_landmark =0

    avg_align = 0
    avg_dealign = 0

    paddle.set_device("gpu" if args.use_gpu else 'cpu')
    faceswap_model = FaceSwap(args.use_gpu)

    id_net = ResNet(block=IRBlock, layers=[3, 4, 23, 3])
    id_net.set_dict(paddle.load('./checkpoints/arcface.pdparams'))

    id_net.eval()

    weight = paddle.load('./checkpoints/MobileFaceSwap_224.pdparams')

    landmarkModel = LandmarkModel(name='landmarks')
    landmarkModel.prepare(ctx_id= 0, det_thresh=0.6, det_size=(640,640))


    
    id_img = cv2.imread(args.source_img_path)

    landmark = landmarkModel.get(id_img)
    if landmark is None:
        print('**** No Face Detect Error ****')
        exit()
    aligned_id_img, _ = align_img(id_img, landmark)

    id_emb, id_feature = get_id_emb(id_net, aligned_id_img)

    faceswap_model.set_model_param(id_emb, id_feature, model_weight=weight)
    faceswap_model.eval()
    vid_list =  os.listdir('/nfs_shared/sign_language/for_metric/raw')

    for i in vid_list:
        latency_start = time.time()

        video_path = os.path.join('/nfs_shared/sign_language/for_metric/raw', i)
        output_path_vid = os.path.join('/nfs_shared/sign_language/for_metric/mobilefaceswap/video')
        output_path_frames_base  = os.path.join('/nfs_shared/sign_language/for_metric/mobilefaceswap/frames', str(i))

        if not os.path.isdir(output_path_frames_base ):
            os.makedirs(output_path_frames_base )
    
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        cap = cv2.VideoCapture()
        cap.open(video_path)
        videoWriter = cv2.VideoWriter(os.path.join(output_path_vid, os.path.basename(video_path)), fourcc, cap.get(cv2.CAP_PROP_FPS), (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
        all_f = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        num = 0
        fps_count = 0

        total_source_landmark_time = 0
        total_unet_time = 0

        total_align_time = 0
        total_dealign_time =0

        for i in tqdm(range(int(all_f))):
            ret, frame = cap.read()
            start = time.time()

            source_landmark_start= time.time()
            landmark = landmarkModel.get(frame)
            source_landmark_time = time.time() - source_landmark_start

            total_source_landmark_time += source_landmark_time

            if landmark is not None:
                align_start = time.time()
                att_img, back_matrix = align_img(frame, landmark)
                align_time = time.time() - align_start
                total_align_time+= align_time

                att_img = cv2paddle(att_img)
                
                unet_start = time.time()
                res, mask = faceswap_model(att_img)
                unet_time = time.time() - unet_start

                total_unet_time += unet_time

                res = paddle2cv(res)
                mask = np.transpose(mask[0].numpy(), (1, 2, 0))

                dealign_start = time.time()
                res = dealign(res, frame, back_matrix, mask)
                dealign_time = time.time() - dealign_start
                total_dealign_time+= dealign_time

                frame = res

                spf = time.time() - start
                fps_count+=spf

                output_path_frames = os.path.join(output_path_frames_base,  f"{num}.jpg")
                cv2.imwrite(output_path_frames, frame)
                num+=1

            else:
                print('**** No Face Detect Error ****')
            videoWriter.write(frame)
        print("for this vid, it takes for processing 1 frame:", fps_count/(num+1))

        print("for this vid, source landmark processsing time per 1 frame:", total_source_landmark_time/(num+1))
        print("for this vid, unet processsing time per 1 frame:", total_unet_time/(num+1))

        print("for this vid, align processsing time per 1 frame:", total_align_time/(num+1))
        print("for this vid, dealign processsing time per 1 frame:", total_dealign_time/(num+1))

        avg_spf+= fps_count/(num+1)
        avg_unet+= total_unet_time/(num+1)
        avg_landmark += total_source_landmark_time/(num+1)

        avg_dealign+= total_dealign_time/(num+1)
        avg_align+= total_align_time/(num+1)

        cap.release()
        videoWriter.release()
    
        latency_for_one_vid = time.time() - latency_start
        print("for processing this vid, it takes:", latency_for_one_vid)
        total_latency +=latency_for_one_vid

    print("total_latency:", total_latency)
    print("average_latency:", total_latency/100)

    print("average secondperframe:", avg_spf/100)
    print("average source landmark extract time:", avg_landmark/100)
    print("average unet processing time:", avg_unet/100)

    print("average align processing time:", avg_align/100)
    print("average dealign processing time:", avg_dealign/100)



if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="MobileFaceSwap Test")

    parser = argparse.ArgumentParser(description="MobileFaceSwap Test")
    parser.add_argument('--source_img_path', type=str, help='path to the source image')
    parser.add_argument('--output_path', type=str, default='results', help='path to the output videos')
    parser.add_argument('--image_size', type=int, default=224,help='size of the test images (224 SimSwap | 256 FaceShifter)')
    parser.add_argument('--merge_result', type=bool, default=True, help='output with whole image')
    parser.add_argument('--use_gpu', type=bool, default=False)

    args = parser.parse_args()
    video_test(args)