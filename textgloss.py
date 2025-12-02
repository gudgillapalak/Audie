import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Embedding, AdditiveAttention
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

file_path = open("file12.txt")
english_sentences = []
asl_sentences = []


with open("file12.txt") as file:
        for line in file:

            if not line.strip():
                continue


            parts = line.strip().split('\t')


            if len(parts) == 2:
                english_part = parts[0].strip()
                asl_part = parts[1].strip()


                english_sentences.append(english_part)

                asl_sentences.append(f"<start> {asl_part} <end>")
                # start and end is to know when to start and stop for model
                    # this cant be omitted




if not english_sentences or not asl_sentences:
    print("\n---! ERROR !---")
    print("Failed to load any data from the file.")
    print("Please check your 'file12.txt' and ensure it is formatted correctly:")
    print("1. Each line has: english_sentence <TAB> asl_sentence")
    print("2. You are using a real Tab character, not multiple spaces.")
    exit()

print(f"Successfully loaded {len(english_sentences)} sentence pairs.")


num_samples = 10000
train_english = english_sentences[:num_samples]
train_asl = asl_sentences[:num_samples]
# Tokenize
eng_tokenizer = Tokenizer()
eng_tokenizer.fit_on_texts(english_sentences)
encoder_seqs = eng_tokenizer.texts_to_sequences(english_sentences)

asl_tokenizer = Tokenizer(filters='')
asl_tokenizer.fit_on_texts(asl_sentences)
decoder_seqs = asl_tokenizer.texts_to_sequences(asl_sentences)

num_encoder_tokens = len(eng_tokenizer.word_index) + 1
num_decoder_tokens = len(asl_tokenizer.word_index) + 1

max_encoder_len = max(len(seq) for seq in encoder_seqs)
max_decoder_len = max(len(seq) for seq in decoder_seqs)

encoder_input_data = pad_sequences(encoder_seqs, maxlen=max_encoder_len, padding='post')
decoder_input_data = pad_sequences(decoder_seqs, maxlen=max_decoder_len, padding='post')

# Prepare decoder target data (shifted left)
decoder_target_data = np.zeros_like(decoder_input_data)
decoder_target_data[:, :-1] = decoder_input_data[:, 1:]
decoder_target_data = np.expand_dims(decoder_target_data, -1)

# Model params
embedding_dim = 128
latent_dim = 256

# Encoder
encoder_inputs = Input(shape=(None,), name='encoder_inputs')
enc_emb = Embedding(num_encoder_tokens, embedding_dim, name='encoder_embedding')(encoder_inputs)
encoder_outputs, state_h, state_c = LSTM(latent_dim, return_sequences=True, return_state=True, name='encoder_lstm')(enc_emb)
encoder_states = [state_h, state_c]

# Decoder
decoder_inputs = Input(shape=(None,), name='decoder_inputs')
dec_emb_layer = Embedding(num_decoder_tokens, embedding_dim, name='decoder_embedding')
dec_emb = dec_emb_layer(decoder_inputs)
decoder_lstm = LSTM(latent_dim, return_sequences=True, return_state=True, name='decoder_lstm')
decoder_outputs, _, _ = decoder_lstm(dec_emb, initial_state=encoder_states)

# Attention
attention = AdditiveAttention(name="attention_layer")
attention_output = attention([decoder_outputs, encoder_outputs])

# Combine context with decoder outputs
decoder_concat_input = tf.concat([decoder_outputs, attention_output], axis=-1)

# Final output layer
decoder_dense = Dense(num_decoder_tokens, activation='softmax', name='output_dense')
decoder_outputs = decoder_dense(decoder_concat_input)

# Define model
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)
model.compile(optimizer=Adam(0.001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train
model.fit([encoder_input_data, decoder_input_data], decoder_target_data,
          batch_size=2, epochs=30, verbose=1)

# Inference setup
encoder_model_inf = Model(encoder_inputs, [encoder_outputs, state_h, state_c])

decoder_state_input_h = Input(shape=(latent_dim,))
decoder_state_input_c = Input(shape=(latent_dim,))
decoder_hidden_state_input = Input(shape=(max_encoder_len, latent_dim))

dec_emb2 = dec_emb_layer(decoder_inputs)
decoder_outputs2, state_h2, state_c2 = decoder_lstm(dec_emb2, initial_state=[decoder_state_input_h, decoder_state_input_c])
attention_out2 = attention([decoder_outputs2, decoder_hidden_state_input])
decoder_concat2 = tf.concat([decoder_outputs2, attention_out2], axis=-1)
decoder_outputs2 = decoder_dense(decoder_concat2)

decoder_model_inf = Model(
    [decoder_inputs, decoder_hidden_state_input, decoder_state_input_h, decoder_state_input_c],
    [decoder_outputs2, state_h2, state_c2]
)

# Reverse token lookup
reverse_asl_index = {v: k for k, v in asl_tokenizer.word_index.items()}
reverse_asl_index[0] = ''

def decode_sequence(input_seq):
    encoder_outs, state_h, state_c = encoder_model_inf.predict(input_seq, verbose=0)
    target_seq = np.zeros((1, 1))
    target_seq[0, 0] = asl_tokenizer.word_index['<start>']
    stop = False
    decoded = []
    while not stop:
        output_tokens, h, c = decoder_model_inf.predict([target_seq, encoder_outs, state_h, state_c], verbose=0)
        sampled_index = np.argmax(output_tokens[0, -1, :])
        sampled_word = reverse_asl_index.get(sampled_index, '')
        if sampled_word == '<end>' or len(decoded) > max_decoder_len:
            stop = True
        else:
            decoded.append(sampled_word)
        target_seq[0, 0] = sampled_index
        state_h, state_c = h, c
    return ' '.join(decoded)

# Test
test_sentences = ["When should we start"]
for sent in test_sentences:
    seq = eng_tokenizer.texts_to_sequences([sent])
    seq = pad_sequences(seq, maxlen=max_encoder_len, padding='post')
    print("English:", sent)
    print("ASL:", decode_sequence(seq))
