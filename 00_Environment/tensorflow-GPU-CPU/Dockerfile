# GPU, jupyter interpreter, base image
#FROM tensorflow/tensorflow:latest-gpu-jupyter

# GPU, python interpreter, base image
# FROM tensorflow/tensorflow:latest-gpu

# CPU, jupyter interpreter, base image
FROM tensorflow/tensorflow:latest-jupyter

# CPU, python interpreter, base image
# FROM tensorflow/tensorflow

# uncomment if no GPU
# FROM tensorflow/tensorflow

# Définit le répertoire de travail dans le conteneur
WORKDIR /app/tf

# Copie le fichier Python et les dépendances
COPY ./requirements.txt /app/tf/

# Installe les dépendances Python spécifiées dans le fichier requirements.txt
RUN pip install -r requirements.txt


