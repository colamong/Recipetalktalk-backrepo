# AWS 배포 가이드 - 나만의 AI 요리 비서

이 가이드는 **나만의 AI 요리 비서** 전체 시스템(백엔드 + 프론트엔드)을 AWS 환경에서 Docker Compose를 사용하여 프로덕션 배포하는 방법을 설명합니다.

## 🏗️ 아키텍처 개요

```
┌─────────────────────────────────────────────────────────────┐
│                     AWS EC2 Instance                        │
│                                                             │
│  ┌──────────────┐    ┌─────────────────────────────────────┐│
│  │   Nginx      │    │          Backend Service           ││
│  │  (Port 80)   │────│      FastAPI + RAG Chain          ││
│  │              │    │         (Port 8000)                ││
│  │              │    │                                     ││
│  │ ┌──────────┐ │    │ • LangChain + Upstage Solar-Pro   ││
│  │ │Frontend  │ │    │ • Pinecone Vector DB               ││
│  │ │Vue.js SPA│ │    │ • LangSmith Hub 프롬프트           ││
│  │ │          │ │    │ • DuckDuckGo + Firecrawl Fallback  ││
│  │ └──────────┘ │    │                                     ││
│  └──────────────┘    └─────────────────────────────────────┘│
│                                                             │
│  Container Network: 172.20.0.0/16                          │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 빠른 시작

### 1. 사전 요구사항

#### AWS EC2 인스턴스
- **인스턴스 타입**: t3.medium 이상 (최소 4GB RAM 권장)
- **OS**: Ubuntu 20.04 LTS 이상
- **보안 그룹**: 포트 80, 443, 8000 개방
- **저장소**: 최소 20GB

#### 필수 소프트웨어
```bash
# Docker & Docker Compose 설치
sudo apt update
sudo apt install -y docker.io docker-compose
sudo systemctl start docker
sudo systemctl enable docker
sudo usermod -aG docker $USER

# 재로그인 후 확인
docker --version
docker-compose --version
```

#### API 키 준비
- **Upstage API Key** (필수): [Upstage Console](https://console.upstage.ai/)
- **Pinecone API Key** (필수): [Pinecone Console](https://app.pinecone.io/)
- **LangSmith API Key** (필수): [LangSmith](https://smith.langchain.com/)
- **Firecrawl API Key** (선택): [Firecrawl](https://firecrawl.dev/)

### 2. 레포지토리 설정

```bash
# 작업 디렉토리 생성
mkdir ~/ai-cooking-assistant
cd ~/ai-cooking-assistant

# 백엔드와 프론트엔드 레포지토리 클론
git clone [back_repo_url] back_repo
git clone [front_repo_url] front_repo

# 디렉토리 구조 확인
tree -L 2
# .
# ├── back_repo/
# │   ├── main.py
# │   ├── rag_chain.py
# │   ├── aws/
# │   └── ...
# └── front_repo/
#     ├── vue-parcel-app/
#     └── ...
```

### 3. AWS 배포 파일 설정

```bash
# AWS 전용 설정 파일들을 루트로 복사
cp ./back_repo/aws/docker-compose.yml ./docker-compose.yml
cp ./back_repo/aws/Dockerfile ./back_repo/Dockerfile
cp ./back_repo/aws/requirements-optimized.txt ./back_repo/requirements-optimized.txt

# 파일 복사 확인
ls -la
```

### 4. 환경변수 설정

```bash
# .env 파일 생성
cat > .env << EOF
# ===================
# 필수 API 키
# ===================
UPSTAGE_API_KEY=your_upstage_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
LANGSMITH_API_KEY=your_langsmith_api_key_here

# ===================
# 선택사항 (Fallback)
# ===================
FIRECRAWL_API_KEY=your_firecrawl_api_key_here

# ===================
# Docker 설정
# ===================
PYTHONUNBUFFERED=1
PYTHONDONTWRITEBYTECODE=1
VUE_APP_API_URL=/api
EOF

# 권한 설정 (보안상 중요)
chmod 600 .env
```

### 5. 시스템 배포

```bash
# 전체 시스템 배포 (최초 배포)
docker-compose up -d

# 배포 상태 확인
docker-compose ps

# 로그 실시간 모니터링
docker-compose logs -f

# 개별 서비스 로그 확인
docker-compose logs backend
docker-compose logs frontend
```

### 6. 배포 확인

```bash
# 서비스 상태 확인
curl http://localhost/           # 프론트엔드 확인
curl http://localhost/api/       # 백엔드 API 확인

# 헬스체크 확인
docker-compose exec backend curl -f http://localhost:8000/
docker-compose exec frontend curl -f http://localhost/
```

## 🔧 상세 설정 및 관리

### Docker Compose 서비스 구성

#### Backend 서비스
```yaml
backend:
  build:
    context: ./back_repo
    dockerfile: Dockerfile        # 프로덕션 최적화 Dockerfile
  container_name: recipe-chatbot-backend
  restart: unless-stopped
  environment:
    - PYTHONUNBUFFERED=1
    - PYTHONDONTWRITEBYTECODE=1
  ports:
    - "8000:8000"
  volumes:
    - ./back_repo:/app
    - backend_logs:/app/logs      # 로그 영구 저장
  networks:
    - chatbot-network
  healthcheck:                    # 자동 헬스체크
    test: ["CMD", "curl", "-f", "http://localhost:8000/"]
    interval: 30s
    timeout: 10s
    retries: 3
    start_period: 40s
```

#### Frontend 서비스 (Nginx)
```yaml
frontend:
  build:
    context: ./front_repo/vue-parcel-app
    dockerfile: Dockerfile
    args:
      - VUE_APP_API_URL=/api      # API 프록시 경로
  container_name: recipe-chatbot-frontend
  restart: unless-stopped
  ports:
    - "80:80"
    - "443:443"
  networks:
    - chatbot-network
  environment:
    - VUE_APP_API_URL=/api
  healthcheck:
    test: ["CMD", "wget", "--no-verbose", "--tries=1", "--spider", "http://localhost/"]
    interval: 30s
    timeout: 10s
    retries: 3
    start_period: 20s
```

### 프로덕션 최적화 기능

#### 백엔드 최적화
- **멀티스테이지 빌드**: 이미지 크기 최소화
- **CPU 전용 PyTorch**: 서버 환경에 최적화
- **Non-root 사용자**: 보안 강화
- **의존성 휠 캐싱**: 빌드 시간 단축

#### 프론트엔드 최적화
- **Nginx 정적 파일 서빙**: 고성능 웹 서버
- **Gzip 압축**: 대역폭 절약
- **브라우저 캐싱**: 1년 캐시 설정
- **보안 헤더**: XSS, Clickjacking 방지

#### 네트워크 설정
```yaml
networks:
  chatbot-network:
    driver: bridge
    ipam:
      config:
        - subnet: 172.20.0.0/16   # 전용 서브넷
```

## 🛠️ 운영 및 관리

### 일반적인 관리 명령어

```bash
# 서비스 재시작
docker-compose restart

# 특정 서비스만 재시작
docker-compose restart backend
docker-compose restart frontend

# 서비스 중지
docker-compose down

# 볼륨까지 완전 삭제
docker-compose down -v

# 이미지 강제 재빌드
docker-compose up -d --build

# 리소스 사용량 모니터링
docker stats

# 컨테이너 내부 접속
docker-compose exec backend bash
docker-compose exec frontend sh
```

### 로그 관리

```bash
# 실시간 로그 (전체)
docker-compose logs -f

# 실시간 로그 (백엔드만)
docker-compose logs -f backend

# 로그 파일 위치
ls -la ./back_repo/logs/          # 백엔드 로그
docker logs recipe-chatbot-frontend  # 프론트엔드 로그

# 로그 로테이션 설정 (docker-compose.yml에 추가)
logging:
  driver: "json-file"
  options:
    max-size: "100m"
    max-file: "3"
```

### 백업 및 복원

```bash
# 환경변수 백업
cp .env .env.backup

# 로그 백업
tar -czf logs-backup-$(date +%Y%m%d).tar.gz ./back_repo/logs/

# 전체 설정 백업
tar -czf aws-deployment-backup-$(date +%Y%m%d).tar.gz \
  docker-compose.yml .env ./back_repo/aws/
```

## 🔒 보안 설정

### 컨테이너 보안
- **Non-root 사용자**: 모든 컨테이너가 non-root로 실행
- **읽기 전용 파일시스템**: 보안 강화 옵션
- **최소 권한 원칙**: 필요한 포트만 노출

### 네트워크 보안
```bash
# AWS 보안 그룹 설정
# 인바운드 규칙:
# - HTTP (80): 0.0.0.0/0
# - HTTPS (443): 0.0.0.0/0
# - SSH (22): [Your IP]/32
# - Custom (8000): [Optional] 직접 API 접근

# 아웃바운드 규칙:
# - All traffic: 0.0.0.0/0 (API 호출용)
```

### 환경변수 보안
```bash
# .env 파일 권한 설정
chmod 600 .env

# Git에서 제외
echo ".env" >> .gitignore

# AWS Systems Manager Parameter Store 사용 (고급)
# Docker Secrets 사용 (Docker Swarm)
```

## 📊 모니터링 및 성능 튜닝

### 리소스 모니터링

```bash
# 실시간 리소스 사용량
docker stats --format "table {{.Container}}\t{{.CPUPerc}}\t{{.MemUsage}}\t{{.NetIO}}"

# 디스크 사용량
df -h
docker system df

# 컨테이너별 상세 정보
docker inspect recipe-chatbot-backend
docker inspect recipe-chatbot-frontend
```

### 성능 튜닝

#### 백엔드 성능 최적화
```bash
# 메모리 제한 설정 (docker-compose.yml에 추가)
deploy:
  resources:
    limits:
      memory: 2G
    reservations:
      memory: 1G

# CPU 제한 설정
cpus: '1.0'
```

#### 프론트엔드 성능 최적화
```nginx
# nginx.conf 최적화
worker_processes auto;
worker_connections 1024;

# Gzip 압축 레벨 조정
gzip_comp_level 6;

# 캐시 설정 최적화
location ~* \.(js|css|png|jpg|jpeg|gif|ico|svg)$ {
    expires 1y;
    add_header Cache-Control "public, immutable";
}
```

## 🚨 트러블슈팅

### 일반적인 문제 해결

#### 1. 컨테이너 시작 실패
```bash
# 로그 확인
docker-compose logs backend
docker-compose logs frontend

# 환경변수 확인
docker-compose config

# 포트 충돌 확인
sudo netstat -tlnp | grep :80
sudo netstat -tlnp | grep :8000
```

#### 2. API 키 오류
```bash
# 환경변수 로드 확인
docker-compose exec backend env | grep -E "(UPSTAGE|PINECONE|LANGSMITH)"

# API 키 유효성 테스트
curl -H "Authorization: Bearer YOUR_UPSTAGE_KEY" \
  https://api.upstage.ai/v1/solar/models
```

#### 3. 메모리 부족
```bash
# 메모리 사용량 확인
free -h
docker stats

# 스왑 설정 (필요시)
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

#### 4. 네트워크 연결 문제
```bash
# 컨테이너 간 연결 테스트
docker-compose exec frontend curl http://backend:8000/

# DNS 확인
docker-compose exec backend nslookup frontend
docker-compose exec frontend nslookup backend
```

### 로그 분석

```bash
# 백엔드 에러 로그 필터링
docker-compose logs backend | grep -i error

# 프론트엔드 접근 로그 분석
docker-compose exec frontend tail -f /var/log/nginx/access.log

# API 응답 시간 분석
grep "Response time" ./back_repo/response_times.log | tail -20
```

## 🔄 업데이트 및 배포 절차

### 롤링 업데이트

```bash
# 1. 코드 업데이트
cd ~/ai-cooking-assistant
git -C back_repo pull origin main
git -C front_repo pull origin main

# 2. 백엔드 업데이트 (다운타임 최소화)
docker-compose up -d --no-deps --build backend

# 3. 프론트엔드 업데이트
docker-compose up -d --no-deps --build frontend

# 4. 헬스체크 확인
sleep 30
curl -f http://localhost/
curl -f http://localhost/api/
```

### Blue-Green 배포 (고급)

```bash
# 새 버전 병렬 배포
docker-compose -f docker-compose.yml -f docker-compose.new.yml up -d

# 트래픽 전환 전 테스트
curl http://localhost:8001/  # 새 백엔드 테스트

# 트래픽 전환 (로드밸런서 설정 변경)
# ... 로드밸런서 설정 업데이트

# 이전 버전 정리
docker-compose -f docker-compose.old.yml down
```

## 📈 확장 계획

### 수평 확장 (Load Balancing)
```yaml
# docker-compose.scale.yml
version: '3.8'
services:
  backend:
    scale: 3  # 백엔드 인스턴스 3개

  nginx-lb:
    image: nginx:alpine
    volumes:
      - ./nginx-lb.conf:/etc/nginx/nginx.conf
    ports:
      - "80:80"
    depends_on:
      - backend
```

### 데이터베이스 추가
```yaml
  redis:
    image: redis:alpine
    restart: unless-stopped
    volumes:
      - redis_data:/data
    networks:
      - chatbot-network

volumes:
  redis_data:
```

### 모니터링 스택 추가
```yaml
  prometheus:
    image: prom/prometheus
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml

  grafana:
    image: grafana/grafana
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
```

---

## 📞 지원 및 문의

배포 과정에서 문제가 발생하거나 추가 도움이 필요한 경우:

1. **로그 수집**: `docker-compose logs > debug.log`
2. **시스템 정보**: `docker info > system-info.txt`
3. **설정 내용**: `docker-compose config > config.yml`

이 정보를 첨부하여 기술 지원팀에 문의해주세요.

---

**🎯 성공적인 AWS 배포를 위한 체크리스트**

- [ ] EC2 인스턴스 사양 확인 (최소 4GB RAM)
- [ ] 보안 그룹 포트 개방 (80, 443, 8000)
- [ ] Docker & Docker Compose 설치
- [ ] 모든 API 키 준비 및 설정
- [ ] 레포지토리 클론 및 파일 복사
- [ ] 환경변수 파일 생성 (.env)
- [ ] Docker Compose 배포 실행
- [ ] 헬스체크 및 접근 테스트
- [ ] 로그 모니터링 설정
- [ ] 백업 및 업데이트 절차 숙지

축하합니다! 🎉 **나만의 AI 요리 비서**가 AWS에서 성공적으로 실행되고 있습니다.