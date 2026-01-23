\# Face Classification with Convolutional Neural Networks



This project explores convolutional neural network (CNN) design choices for face classification under limited-data constraints.

Rather than optimizing for maximum accuracy, the emphasis is on \*\*experimental rigor\*\*, \*\*architectural reasoning\*\*, and \*\*generalization behavior\*\*.



The project was motivated by coursework in \*\*Biometrics and Security\*\*, with a focus on face recognition and pattern-based classification.



---



\## 📁 Repository Structure



face-cnn/

├── data/

│ ├── preprocessing.py # Dataset extraction and preprocessing pipeline

│ └── README.md

├── models/

│ ├── baseline.py # Baseline CNN architecture

│ └── custom\_cnn.py # Deeper CNN with Flatten / GAP ablation

├├── experiments/

│ ├── baseline/

│ │ ├── metrics.txt

│ │ ├── history.json

│ │ ├── confusion\_matrix.npy

│ │ └── params.txt

│ ├── custom\_flatten/

│ └── custom\_gap/

├── train.py # Runs all experiments using a shared pipeline

├── requirements.txt

└── README.md





Raw images and dataset archives are not committed to the repository.



---



\## 🧠 Models Evaluated



Three CNN configurations were evaluated using an identical training pipeline.



\### 1. Baseline CNN

A minimal convolutional network used to establish a performance floor.

\- Two convolutional layers

\- Max pooling

\- No batch normalization or dropout



\### 2. Custom CNN (Flatten Head)

A deeper architecture inspired by VGG-style convolutional blocks.

\- Multiple convolutional blocks

\- Batch normalization and dropout

\- Fully connected head using `Flatten`



\### 3. Custom CNN (Global Average Pooling Head)

Identical to the custom CNN above, except:

\- `Flatten` is replaced with \*\*Global Average Pooling (GAP)\*\*



This ablation isolates the effect of pooling strategy on model capacity and generalization.



---



\## 🔬 Experimental Setup



All experiments were conducted under \*\*identical conditions\*\*:

\- Same dataset split

\- Same data augmentation

\- Same optimizer, learning rate, and callbacks

\- Same evaluation metrics



The \*\*only variable across experiments is the model architecture\*\*, ensuring fair and controlled comparisons.



---



\## 📊 Evaluation Metrics



Models were evaluated on a held-out validation set using:

\- Accuracy

\- Precision

\- Recall

\- Confusion matrix

\- Per-class classification reports



Results for each experiment are saved under:



experiments/<experiment\_name>/

├── metrics.txt

├── history.json

├── confusion\_matrix.npy

└── params.txt





---



\## 📈 Key Observations



\- The baseline CNN outperformed the deeper Flatten-based model at convergence, indicating that increased model capacity can harm generalization under limited data.

\- The Flatten-based model often achieved higher validation accuracy during the \*\*first training epoch\*\*, but this advantage did not persist as training progressed.

\- Replacing Flatten with Global Average Pooling significantly reduced parameter count while maintaining comparable validation accuracy.

\- GAP improved training stability by reducing sensitivity to spatial memorization.



---



\## 🧠 Discussion



These results highlight the \*\*bias–variance tradeoff\*\* in practice.

On small datasets, architectural simplicity and inductive bias can outweigh raw model capacity.

Early-epoch performance is not a reliable indicator of final generalization, emphasizing the importance of evaluating models over full training runs.



---



\## 🛠️ Technologies Used



\- Python

\- TensorFlow / Keras

\- NumPy

\- Pandas

\- scikit-learn



--



\## 🚀 How to Run



1\. Place the dataset archive in the project root.

2\. Install dependencies:

   ```bash

   pip install -r requirements.txt

3\. Run all experiments: python train.py

