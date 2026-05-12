import cv2

url = "http://192.168.137.209:4747/mjpegfeed"

cap = cv2.VideoCapture(url)

if not cap.isOpened():
    print("❌ Impossible d'ouvrir la caméra DroidCam")
else:
    print("✅ Caméra connectée !")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Erreur de lecture")
            break

        cv2.imshow("DroidCam", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()