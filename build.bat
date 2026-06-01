@echo off
echo Building Medical AI App with PyInstaller...

REM Thêm thư mục models và checkpoints
pyinstaller --noconsole --onedir ^
    --add-data "models.py;." ^
    --add-data "app;app" ^
    --add-data "checkpoints/EXP4_ViT_ViM_best.pth;checkpoints" ^
    --add-data "checkpoints/EXP4_ViT_ViM_vim_params.pt;checkpoints" ^
    --add-data "runs/detect/runs/isic_final/lesion_model_12_gpu-3/weights/best.pt;runs/detect/runs/isic_final/lesion_model_12_gpu-3/weights" ^
    app_main.py

echo Build complete. The output is in the 'dist/app_main' folder.
pause
