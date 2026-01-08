import cv2
import pytesseract
import imutils

plate_cascade = cv2.CascadeClassifier(
    "haarcascade_russian_plate_number.xml"
)

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = imutils.resize(frame, width=600)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    plates = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(100, 30)
    )

    for (x, y, w, h) in plates:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        plate_img = gray[y:y+h, x:x+w]
        plate_img = cv2.bilateralFilter(plate_img, 11, 17, 17)
        _, plate_img = cv2.threshold(
            plate_img, 150, 255, cv2.THRESH_BINARY
        )

        text = pytesseract.image_to_string(
            plate_img, config="--psm 8"
        )

        cv2.putText(
            frame,
            text.strip(),
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

    cv2.imshow("Number Plate Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
