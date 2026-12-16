FROM spark-ds41f:1214
COPY parent.sha256 patched.sha256 engine.patch /opt/spark-wob/
RUN set -eu; cd /opt/spark-ds41f/candidate; \
    sha256sum -c /opt/spark-wob/parent.sha256; \
    sed 's|/usr/local/lib/python3.14/dist-packages/|/opt/spark-ds41f/candidate/spark_ds41/|' /opt/spark-wob/parent.sha256 | sha256sum -c -; \
    test ! -e spark_ds41/spark_ds41/tilelang/wob_sidecar.py; \
    patch --batch --forward -F 0 -p1 < /opt/spark-wob/engine.patch; \
    for src in $(awk '$2 ~ /^\/opt\/spark-ds41f\/candidate\/spark_ds41\// {print $2}' /opt/spark-wob/patched.sha256); do \
        cp "$src" "/usr/local/lib/python3.14/dist-packages/${src#/opt/spark-ds41f/candidate/spark_ds41/}"; \
    done; \
    sha256sum -c /opt/spark-wob/patched.sha256; \
    find /usr/local/lib/python3.14/dist-packages/spark_ds41 spark_ds41/spark_ds41 vllm/vllm -name '*.pyc' -delete
