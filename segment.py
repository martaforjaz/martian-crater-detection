import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Conv2DTranspose, Concatenate, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

# Carregar os dados
X_train = np.load('Xtrain2_b.npy')
Y_train = np.load('Ytrain2_b.npy')
X_test = np.load('Xtest2_b.npy')

# Verificar e redimensionar os dados
X_train = X_train.reshape((-1, 48, 48, 1))  # Supondo que são imagens de 48x48 em escala de cinza
Y_train = Y_train.reshape((-1, 48, 48, 1))
X_test = X_test.reshape((-1, 48, 48, 1))

# Dividir dados em treinamento e validação
X_train, X_val, Y_train, Y_val = train_test_split(X_train, Y_train, test_size=0.2, random_state=42)

# Função de Augmentation para favorecer a classe minoritária
def minority_class_augmentation(X, Y, batch_size=16, minority_threshold=0.05):
    """
    Aumenta os dados favorecendo imagens com a classe minoritária (ex. crateras).
    
    Args:
        X (numpy array): Imagens de entrada (ex. X_train).
        Y (numpy array): Máscaras de saída (ex. Y_train).
        batch_size (int): Tamanho do lote (batch size) para a geração.
        minority_threshold (float): Fração mínima de pixels da classe minoritária (crateras) para aplicar augmentation.
        
    Returns:
        generator: Um gerador de dados aumentado apenas para imagens que contêm a classe minoritária.
    """
    # Configuração de augmentation para favorecer a classe minoritária
    data_gen_args = dict(horizontal_flip=True,
                         vertical_flip=True,
                         rotation_range=15,
                         zoom_range=0.1,
                         width_shift_range=0.1,
                         height_shift_range=0.1)
    
    image_data_gen = ImageDataGenerator(**data_gen_args)
    mask_data_gen = ImageDataGenerator(**data_gen_args)

    # Criar uma lista para armazenar índices de imagens com a classe minoritária
    minority_indices = []
    
    for i in range(Y.shape[0]):
        # Calcular a fração de pixels da classe minoritária (ex. crateras)
        minority_fraction = np.sum(Y[i] > 0) / Y[i].size
        
        # Incluir o índice se a fração da classe minoritária for superior ao threshold
        if minority_fraction >= minority_threshold:
            minority_indices.append(i)
    
    # Filtrar as imagens e máscaras com base nos índices da classe minoritária
    X_minority = X[minority_indices]
    Y_minority = Y[minority_indices]
    
    # Gerar imagens aumentadas apenas para a classe minoritária
    image_gen = image_data_gen.flow(X_minority, batch_size=batch_size, seed=42)
    mask_gen = mask_data_gen.flow(Y_minority, batch_size=batch_size, seed=42)

    # Gerador que fornece imagens e máscaras aumentadas
    while True:
        yield next(image_gen), next(mask_gen)

# Função para criar o modelo U-Net com batch normalization
def unet_model(input_size=(48, 48, 1)):
    inputs = Input(input_size)
    
    # Encoder
    conv1 = Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    conv1 = BatchNormalization()(conv1)
    conv1 = Dropout(0.2)(conv1)
    conv1 = Conv2D(64, (3, 3), activation='relu', padding='same')(conv1)
    pool1 = MaxPooling2D((2, 2))(conv1)
    
    conv2 = Conv2D(128, (3, 3), activation='relu', padding='same')(pool1)
    conv2 = BatchNormalization()(conv2)
    conv2 = Dropout(0.2)(conv2)
    conv2 = Conv2D(128, (3, 3), activation='relu', padding='same')(conv2)
    pool2 = MaxPooling2D((2, 2))(conv2)
    
    # Bottleneck
    conv3 = Conv2D(256, (3, 3), activation='relu', padding='same')(pool2)
    conv3 = BatchNormalization()(conv3)
    conv3 = Dropout(0.3)(conv3)
    conv3 = Conv2D(256, (3, 3), activation='relu', padding='same')(conv3)
    
    # Decoder
    up4 = Conv2DTranspose(128, (2, 2), strides=(2, 2), padding='same')(conv3)
    up4 = Concatenate()([up4, conv2])
    conv4 = Conv2D(128, (3, 3), activation='relu', padding='same')(up4)
    conv4 = BatchNormalization()(conv4)
    conv4 = Dropout(0.2)(conv4)
    conv4 = Conv2D(128, (3, 3), activation='relu', padding='same')(conv4)
    
    up5 = Conv2DTranspose(64, (2, 2), strides=(2, 2), padding='same')(conv4)
    up5 = Concatenate()([up5, conv1])
    conv5 = Conv2D(64, (3, 3), activation='relu', padding='same')(up5)
    conv5 = BatchNormalization()(conv5)
    conv5 = Dropout(0.2)(conv5)
    conv5 = Conv2D(64, (3, 3), activation='relu', padding='same')(conv5)
    
    outputs = Conv2D(1, (1, 1), activation='sigmoid')(conv5)
    
    return Model(inputs=[inputs], outputs=[outputs])

# Compilar o modelo
model = unet_model()
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Early Stopping
early_stop = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)

# Ajustar o modelo com augmentação favorecendo a classe minoritária
train_gen = minority_class_augmentation(X_train, Y_train, batch_size=16, minority_threshold=0.05)
history = model.fit(train_gen,
                    validation_data=(X_val, Y_val),
                    steps_per_epoch=len(X_train) // 16,
                    epochs=100,
                    callbacks=[early_stop])

# Avaliação e cálculo da Balanced Accuracy e Confusion Matrix
Y_val_pred = model.predict(X_val)
Y_val_pred = (Y_val_pred > 0.5).astype(int)

# Balanced Accuracy
balanced_acc_val = balanced_accuracy_score(Y_val.flatten(), Y_val_pred.flatten())
print("Balanced Accuracy on validation set:", balanced_acc_val)

# Matriz de Confusão
conf_matrix = confusion_matrix(Y_val.flatten(), Y_val_pred.flatten())
print("Confusion Matrix on validation set:")
print(conf_matrix)

# Previsão no conjunto de teste
Y_test_pred = model.predict(X_test)
Y_test_pred = (Y_test_pred > 0.5).astype(int)

# Salvar o vetor de previsões em um arquivo .npy
np.save("Y_test_pred.npy", Y_test_pred)

'''
# Carregar os dados
X_train = np.load('Xtrain2_a.npy')
Y_train = np.load('Ytrain2_a.npy')
X_test = np.load('Xtest2_a.npy')

# Configuração para Data Augmentation
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

# Aumentando os dados de treinamento
augmented_data = []
augmented_labels = []
for i in range(X_train.shape[0]):
    x = X_train[i].reshape((1, *X_train[i].shape, 1))  # Ajuste para canais de cor em grayscale
    y = Y_train[i]
    it = datagen.flow(x, batch_size=1)
    for _ in range(5):  # Gere 5 variações por imagem
        batch = it.next()
        augmented_data.append(batch[0].reshape(X_train[i].shape))
        augmented_labels.append(y)

# Transformar os dados aumentados para arrays numpy
X_train_augmented = np.array(augmented_data)
Y_train_augmented = np.array(augmented_labels)

# Treinamento do modelo com dados aumentados
random_forest = RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
random_forest.fit(X_train_augmented.reshape(X_train_augmented.shape[0], -1), Y_train_augmented)

# Fazer previsões no conjunto de teste
Y_pred = random_forest.predict(X_test.reshape(X_test.shape[0], -1))

# Salvar as previsões
np.save('/mnt/data/Y_pred_random_forest_augmented.npy', Y_pred)

print("Previsões salvas como 'Y_pred_random_forest_augmented.npy'")

# Placeholder para detecção de idade (assumindo que temos uma feature ou modelo de idade)
# Vamos supor que temos um vetor `ages` correspondente a cada imagem de teste
# ages = np.array([idade para cada imagem])  # vetor hipotético
# random_forest_age = RandomForestClassifier()
# random_forest_age.fit(X_train_augmented.reshape(X_train_augmented.shape[0], -1), ages)
# Y_pred_age = random_forest_age.predict(X_test.reshape(X_test.shape[0], -1))
# np.save('/mnt/data/Y_pred_age.npy', Y_pred_age)

# print("Previsões de idade salvas como 'Y_pred_age.npy'")
'''