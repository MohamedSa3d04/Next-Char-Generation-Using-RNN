# Character-Level RNN Text Generator

This is my first project using Recurrent Neural Networks (RNNs).  
I built a simple character-level RNN model with PyTorch to generate text based on a given prefix.

---

## Project Overview
- Task: Character-level text generation  
- Dataset: Custom small set of sentences with an end symbol `$`  
- Model: Simple RNN with one hidden layer  
- Optimizer: AdamW  
- Loss Function: CrossEntropyLoss  

---

## Model Architecture
- RNN(input_size → hidden_size)  
- Linear(hidden_size → output_size)  

Where:  
- `input_size = number of unique characters`  
- `hidden_size = 128`  
- `output_size = number of unique characters`  

---

## Training
Run the training script:
```bash
python char_rnn.py
```

The model trains for 100 epochs on the sample sentences.

---

## Text Generation
The model can generate new text using a given prefix:
```python
print(generate(model, 50, 'By'))
```

Example output (will vary each run):
```
Mohamed IBN SA3D$
```

---

This project marks the start of my journey with RNNs and sequence modeling.
