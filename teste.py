import cv2
import face_recognition

# 1. Sistema reconhece e aprende o rosto da imagem cadastrada
print("Carregando banco de dados de rostos...")
imagem_bruna = face_recognition.load_image_file("Bruna.jpeg")
# Codifica os traços do rosto
bruna_codificada = face_recognition.face_encodings(imagem_bruna)[0]

# Criar listas com os rostos conhecidos
rostos_conhecidos = [bruna_codificada]
nomes_conhecidos = ["Bruna"]

# 2. Inicializar a webcam
webcam = cv2.VideoCapture(0)
print("Sistema pronto! Abrindo webcam...")

while True:
    sucesso, frame = webcam.read()
    if not sucesso:
        print("Não foi possível acessar a webcam.")
        break

    # O face_recognition trabalha melhor/mais rápido com imagens menores e em RGB
    frame_pequeno = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    frame_rgb = cv2.cvtColor(frame_pequeno, cv2.COLOR_BGR2RGB)

    # Encontrar todos os rostos na webcam atual e codificá-los
    localizacao_rostos = face_recognition.face_locations(frame_rgb)
    codificacoes_rostos = face_recognition.face_encodings(frame_rgb, localizacao_rostos)

    # Comparar os rostos da webcam com os rostos conhecidos
    for (topo, direita, fundo, esquerda), rosto_codificado in zip(localizacao_rostos, codificacoes_rostos):
        # Vê se o rosto combina com algum conhecido
        combinacoes = face_recognition.compare_faces(rostos_conhecidos, rosto_codificado)
        nome = "Desconhecido"

        if True in combinacoes:
            indice_combinacao = combinacoes.index(True)
            nome = nomes_conhecidos[indice_combinacao]

        topo *= 4
        direita *= 4
        fundo *= 4
        esquerda *= 4

        # Escolhe a cor: Verde para conhecido, Vermelho para desconhecido
        cor = (0, 255, 0) if nome != "Desconhecido" else (0, 0, 255)

        # Desenha o retângulo ao redor do rosto
        cv2.rectangle(frame, (esquerda, topo), (direita, fundo), cor, 2)

        # Desenha a caixinha do nome
        cv2.rectangle(frame, (esquerda, fundo - 35), (direita, fundo), cor, cv2.FILLED)
        cv2.putText(frame, nome, (esquerda + 6, fundo - 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

    # Mostra o resultado na tela
    cv2.imshow("Sistema de Reconhecimento Facial", frame)

    # Fecha o programa se apertar 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Limpa tudo
webcam.release()
cv2.destroyAllWindows()