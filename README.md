# Waste Image Classifier API

A PyTorch image classifier served with Flask. It identifies **30+ types of household waste** in a photo and returns how to dispose of each one (**recycle**, **compost** or **trash**) with a short tip. It was built to verify photo submissions for a waste-segregation app (Smart India Hackathon).

## Example classes

| Recycle | Compost | Trash |
|---|---|---|
| aluminium cans, glass bottles and jars, cardboard, newspaper, office paper, PET / HDPE plastic bottles, steel cans | food waste, coffee grounds, eggshells, tea bags | paper cups, plastic bags and straws, styrofoam, disposable cutlery, clothing, shoes |

## API

`POST /predict` with an image file (`multipart/form-data`). It returns the predicted class(es), confidence, disposal category and a tip.

## Structure

```
├── api_waste_classifier.py          multi-label model API
├── models/waste_classifier_multilabel.pth
└── SIH_COMBINED/
    ├── app.py                       combined final model API
    ├── models/waste_classifier_final_combined.pth
    └── test_api.py                  sample client
```

## Run it

```bash
pip install torch torchvision flask pillow
cd SIH_COMBINED
python app.py
python test_api.py        # send a test image
```

Runs on GPU (CUDA) if one is available, otherwise on CPU.
