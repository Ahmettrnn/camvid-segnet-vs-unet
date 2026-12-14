CAMVID PROJECT - FIRST STEPS

1. Open this folder as a project in PyCharm.
2. Put your existing CamVid folder next to inspect_camvid.py so the structure is:
   CamVid-Project/
       CamVid/
           train/
           trainannot/
           val/
           valannot/
           test/
           testannot/
       inspect_camvid.py
3. Install PyTorch (CPU version) in the PyCharm Terminal:
   python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
4. Install the other packages:
   python -m pip install -r requirements.txt
5. Run inspect_camvid.py.
6. Copy the complete terminal output and send it back. We will use it to define
   the exact CamVid mask color-to-class mapping and verify file pairing.

Notes:
- torchvision and gradio are not needed for this project.
- Do not rename the dataset folders yet.
- Do not resize or edit the original dataset.
- The first inspection script only reads the dataset; it does not modify files.
