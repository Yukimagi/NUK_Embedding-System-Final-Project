- 主程式是在inference.py、test.py、DHT_Buzz_JetsonNano
- 其中fall.sh請放在tensorRT....專案裡的第一層執行，final專案放入homework資料夾
- 或是你也可以修改fall.sh的路徑解決

## 私密設定與 API Key

先在供應商管理頁撤銷曾經公開的憑證；刪除程式碼或 Git 歷史不會撤銷憑證。只使用你有權限且仍在使用的專案，已停權或不再使用的 Google 專案不要建立替代 key。

1. 複製 `.env.example` 為 `.env`，用本機編輯器填入自己的值；不要把真實值寫進程式碼、README、前端 bundle 或截圖。
2. `.env` 不會自動被所有程式載入。已有 `load_dotenv()` 的 Python 入口會依原設定讀取；其他入口先將變數載入目前 shell，再啟動程式。
3. Bash（在專案根目錄）：`set -a; . ./.env; set +a`。PowerShell 可用 `$env:VARIABLE_NAME = Read-Host "Private value"` 在目前工作階段設定；請勿在指令歷史直接貼入金鑰。不要輸出或記錄環境變數的值。
4. 每個子專案有自己的 `.env.example` 時，在相同資料夾複製為 `.env`；保持原先執行目錄。Production 使用部署平台的 private environment/secret 設定。

[LINE Notify 已於 2025-03-31 結束服務](https://notify-bot.line.me/closing-announce)，不能再申請新的 Notify token。本專案的舊通知整合預設不設定 `LINE_NOTIFY_TOKEN`，此時略過遠端通知而保留本機推論；若要新通知功能，需另外規劃 LINE Messaging API，不能把它的 token 直接填入這個舊介面。

### 提交前檢查

安裝 pre-commit 後執行 `pre-commit install`。本專案使用 Gitleaks v8.30.1，輸出全部遮蔽，不驗證金鑰有效性。完整歷史可執行 `gitleaks git --redact=100 --log-opts="--all --full-history -m" .`；目前檔案可執行 `gitleaks dir --redact=100 .`。GitHub Actions 使用相同固定版本及 checksum。公開 Firebase client config 的規則例外僅限該類 config 路徑與 current_key 欄位，不能當成 restrictions 已檢查或憑證已撤銷的證明。
