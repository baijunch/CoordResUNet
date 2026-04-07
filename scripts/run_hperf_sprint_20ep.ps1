# High-performance sprint: full CoordResUNet (CA + decoupled head), Grasp-Focal in grasp_model.py,
# 20 epochs, all artifacts under E:\ (logs\sprint).
# Run AFTER ablation v2 completes if using a single GPU.
Set-Location "E:\SE-ResUNet\SE-ResUNet"
conda run -n SE-ResUNet python -u train_network.py `
  --network coordnet `
  --dataset jacquard `
  --dataset-path "E:\SE-ResUNet\SE-ResUNet\dataset\Jacquard_Dataset_3" `
  --batch-size 8 `
  --epochs 20 `
  --num-workers 4 `
  --use-focal-pos `
  --description hperf_sprint_20ep_focal `
  --logdir "E:\SE-ResUNet\SE-ResUNet\logs\sprint"
