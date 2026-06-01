import sys
import os
from PyQt6.QtWidgets import QApplication

# Add current dir to sys.path to ensure 'app' and 'models' can be imported
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from app.ui_main import MainWindow
import logging

def setup_logging():
    log_format = '%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s'
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[
            logging.FileHandler("app_debug.log", mode='a', encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )

def main():
    setup_logging()
    logging.info("=== Application Started ===")
    
    # Resolve absolute paths for models based on the executable or script location
    if getattr(sys, 'frozen', False):
        # Running as PyInstaller bundle
        base_dir = sys._MEIPASS
    else:
        # Running as normal Python script
        base_dir = os.path.dirname(os.path.abspath(__file__))
    
    yolo_path = os.path.join(base_dir, 'runs', 'detect', 'runs', 'isic_final', 'lesion_model_12_gpu-3', 'weights', 'best.pt')
    vit_path = os.path.join(base_dir, 'checkpoints', 'EXP6_ViT_384_CrossAtt_ViM_best.pth')
    vim_path = os.path.join(base_dir, 'checkpoints', 'EXP6_ViT_384_CrossAtt_ViM_vim_params.pt')

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    window = MainWindow(yolo_path, vit_path, vim_path)
    window.show()
    
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
