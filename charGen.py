import torch
import torch.nn as nn
import numpy as np

# Define a simple RNN model for character-level text generation
class charRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, n_layers=1):
        super(charRNN, self).__init__()
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Basic RNN layer
        self.rnn = nn.RNN(input_size, hidden_size, num_layers=n_layers, batch_first=True)
        # Fully connected layer to map hidden state to output (character probabilities)
        self.fc = nn.Linear(hidden_size, output_size)
    
    def forward(self, x, hidden):
        out, hidden = self.rnn(x, hidden)   # RNN forward step
        out = self.fc(out)                 # Project hidden state to output size
        return out, hidden

    def no_history_hidden_state(self, batch_size):
        # Start with a hidden state of zeros
        return torch.zeros(self.n_layers, batch_size, self.hidden_size)


# Training data (sentences with a stopping symbol '$')
sequences = [
    "My Name Is Mohamed IBN SA3D$$$$",
    "By Mohamed IBN SA#D the eagle of DNN!$$$$",
    "Instructor Mostafa Saad Ibrahim$$$$"
]

# Build vocabulary of all characters
all_sequences = ''.join(sequences)
all_chars = tuple(set(all_sequences))
cti = {c:i for i, c in enumerate(all_chars)}   # char → index
itc = {i:c for i, c in enumerate(all_chars)}   # index → char

# Hyperparameters
hidden_size = 128
n_layers = 1
n_batches = 1
n_epocs = 100
learning_rate = 0.001

# Initialize model, optimizer, loss function
model = charRNN(len(all_chars), hidden_size, len(all_chars), 1)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
criterion = nn.CrossEntropyLoss()

# Training loop
model.train()
for epoch in range(n_epocs):
    for data in sequences:   # Train on each sentence
        hidden = model.no_history_hidden_state(n_batches)
        seq_len = 15  # Sequence length for training

        for batch in range(0, len(data) - seq_len + 1, seq_len):
            X = torch.zeros(n_batches, seq_len, len(all_chars))   # Input one-hot
            y = torch.zeros(n_batches, seq_len, dtype=torch.long) # Target chars

            for i in range(seq_len):
                s1, s2_out = data[batch+i], data[batch+i+1 if batch + i + 1 < len(data) else 0]
                X[0, i, cti[s1]] = 1
                y[0, i] = cti[s2_out]

                # Forward pass
                output, hidden = model(X, hidden)
                loss = criterion(output.squeeze(0), y.squeeze(0))

                # Backpropagation
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                hidden.detach_()

                # Calculate accuracy (for monitoring)
                answers = torch.max(output.squeeze(0), dim=1)[1]
                acc = torch.sum(answers == y.squeeze(0)) / y.squeeze(0).size()[0]


# Function to generate text from a trained model
def generate(model, max_size, prefix='Get Skilled'):
    model.eval()
    chars = []
    hidden = model.no_history_hidden_state(n_batches)

    # Feed the prefix first
    for char in prefix:
        X = torch.zeros(1, 1, len(all_chars))
        X[0, 0, cti[char]] = 1
        out, hidden = model(X, hidden)

    # Generate characters step by step
    def generate_letter():
        char_probs = torch.softmax(out[0, 0], dim=0).detach().numpy()
        char_index = np.random.choice(len(all_chars), p=char_probs)
        chars.append(itc[char_index])
        return char_index

    for _ in range(max_size):
        char_index = generate_letter()
        if itc[char_index] == '$':   # Stop if end symbol reached
            break
        X = torch.zeros(1, 1, len(all_chars))
        X[0, 0, char_index] = 1
        out, hidden = model(X, hidden)

    return ''.join(chars)


# Example: generate text with prefix "By"
print(generate(model, 50, 'By'))
