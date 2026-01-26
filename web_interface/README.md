# Retinal Segmentation Web Interface

This folder contains a **Streamlit** application to manage the Retinal Segmentation pipeline via a Graphical User Interface.

## Features
- **Project Structure Isolation**: All UI code lives in `web_interface/` and does not modify core project scripts.
- **Config Editor**: Safely edit `config.yaml` with backup functionality.
- **Pipeline Runner**: Execute Data Prep, Training, and Evaluation commands without remembering CLI arguments.
- **Gallery**: Visualise raw frames, masks, and results.

## Prerequisites

You need `streamlit` installed. It is recommended to install it in your virtual environment:

```bash
pip install streamlit
```

## How to Run

From the **project root** directory (where `config.yaml` is located), run:

```bash
streamlit run web_interface/Home.py
```

This will open a browser window (usually at `http://localhost:8501`).

## Directory Structure

```
web_interface/
├── Home.py               # Main entry point
├── README.md             # This file
└── pages/
    ├── 1_Configuration.py
    ├── 2_Run_Pipeline.py
    ├── 3_Gallery.py
    └── 4_File_Browser.py
```
