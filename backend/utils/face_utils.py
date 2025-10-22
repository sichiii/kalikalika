# utils/face_utils.py
import face_recognition

def compare_faces(passport_path, selfie_path):
    """
    比對護照照片與自拍照片
    回傳臉部匹配率（0~1）
    """
    try:
        passport_img = face_recognition.load_image_file(passport_path)
        selfie_img = face_recognition.load_image_file(selfie_path)

        passport_encodings = face_recognition.face_encodings(passport_img)
        selfie_encodings = face_recognition.face_encodings(selfie_img)

        if len(passport_encodings) == 0 or len(selfie_encodings) == 0:
            return 0.0

        passport_encoding = passport_encodings[0]
        selfie_encoding = selfie_encodings[0]

        distance = face_recognition.face_distance([passport_encoding], selfie_encoding)[0]
        match_score = 1 - distance  # 越接近 1 表示越相似
        return round(match_score, 2)
    except Exception as e:
        print("Face compare error:", e)
        return 0.0
