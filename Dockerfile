
# 1. Python base image
FROM python:3.12-slim

# 2. Install system dependencies and SSL certificates
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    build-essential \
    cmake \
    libglib2.0-0 \
    libgomp1 \
    libgl1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libxcb1 \
    libx11-6 \
    libx11-xcb1 \
    libfontconfig1 \
    && update-ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# 3. Configure SSL certificates
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
ENV REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt

# 4. Working directory
WORKDIR /app

# 5. Copy requirements
COPY requirements.txt .

# 6. Upgrade pip
RUN python -m pip install --no-cache-dir --upgrade pip

# 7. Install application dependencies except Streamlit
RUN grep -vi '^streamlit[=<>!~]' requirements.txt > /tmp/requirements.txt \
    && python -m pip install --no-cache-dir -r /tmp/requirements.txt

# 8. Install Streamlit separately
RUN python -m pip install --no-cache-dir --force-reinstall streamlit==1.50.0

# 9. Verify Streamlit installation
RUN python -c "import streamlit; print('Streamlit version:', streamlit.__version__); import streamlit.web.cli as cli; assert callable(cli.main), 'Streamlit CLI main missing'; print('Streamlit installation verified successfully')"

# 10. Copy application
COPY . .

# 11. Expose Streamlit port
EXPOSE 8501

# 12. Start Streamlit
CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
