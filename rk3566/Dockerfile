# mt-photos-ai:rk3566
# MT Photos AI server with Rockchip RK3566 NPU acceleration (face detection +
# face recognition + CLIP image encoder + OCR det/rec/cls) plus built-in watchdog.
FROM devfox101/mt-photos-ai:arm-latest

USER root

# runtime + python bindings
COPY libs/librknnrt.so /usr/lib/librknnrt.so
COPY libs/rknnlite /usr/local/lib/python3.11/site-packages/rknnlite
COPY libs/psutil /usr/local/lib/python3.11/site-packages/psutil
COPY libs/ruamel /usr/local/lib/python3.11/site-packages/ruamel

# application code (RKNN session, CLIP wrapper, face-model patch, watchdog)
COPY app/rknn_session.py /app/rknn_session.py
COPY app/clip.py /app/clip.py
COPY app/server.py /app/server.py
COPY app/watchdog.py /app/watchdog.py
COPY app/ocr_rk.py /app/ocr_rk.py
COPY entrypoint.sh /entrypoint.sh

# converted NPU models
COPY models/det_10g.rknn /root/.insightface/models/buffalo_l/det_10g.rknn
COPY models/w600k_r50.rknn /root/.insightface/models/buffalo_l/w600k_r50.rknn
COPY models/clip_img.rknn /app/utils/vit-b-16.img.rknn
COPY models/clip_txt.rknn /app/utils/vit-b-16.txt.rknn
COPY models/ocr_rknn /app/utils/ocr_rknn

RUN chmod +x /entrypoint.sh \
 && python3 -c "import ast; [ast.parse(open(f).read()) for f in ['/app/server.py','/app/clip.py','/app/rknn_session.py','/app/watchdog.py','/app/ocr_rk.py']]" \
 && echo BUILD_OK

ENV RKNN_DEVICE=on
ENTRYPOINT ["/entrypoint.sh"]
