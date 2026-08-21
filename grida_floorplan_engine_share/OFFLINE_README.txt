GRIDA Offline for Windows
=========================

실행 방법
1. GRIDA_Offline.exe를 더블 클릭합니다.
2. 몇 초 뒤 기본 브라우저에서 GRIDA가 열립니다.
3. 인터넷 연결 없이 예시 도면 분석, A* 경로 계산, 3D 보기,
   PNG/WebM 저장 기능을 사용할 수 있습니다.

저장 위치
- 실행 중 생성되는 업로드와 분석 결과는 EXE 옆의 grida_data 폴더에 저장됩니다.
- 로그: grida_data\grida.log
- 브라우저에서 내보낸 PNG/WebM: Windows 다운로드 폴더

주의
- Windows 기본 브라우저(Edge, Chrome 등)가 필요합니다.
- AI 평면도 인식 기능은 인터넷/API가 필요하므로 오프라인 패키지에서 비활성화됩니다.
- Windows Defender가 최초 실행 파일을 검사하는 동안 시작이 잠시 지연될 수 있습니다.
- 창을 닫아도 백그라운드 서버가 남아 있으면 작업 관리자에서
  GRIDA_Offline.exe를 종료할 수 있습니다.

무결성 확인
- GRIDA_Offline.sha256 파일에 실행 파일의 SHA-256 값이 기록됩니다.
