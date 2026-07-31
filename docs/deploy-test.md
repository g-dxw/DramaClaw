# 部署到 test01（测试环境）

DramaClaw 的测试环境跑在 `test01`（`ops@123.253.224.101`，Debian + Docker 29.6 + Compose v5.3.1）。
以 `test` 分支为部署目标：任何 PR 合并进 `test` 都会触发 GitHub Actions 自动部署。

## 架构

- `test` 分支 = 部署目标。合并 PR 到 `test` 触发 `.github/workflows/deploy-test.yml`。
- GitHub runner 用 `tar | ssh` 把仓库（排除 `.git`/`.env`/`node_modules`）传到 `/opt/dramaclaw`。
- 远端 `docker compose up -d --build` 起 `api` + `web`（`docker-compose.yml`）。
- niffler 网关经仓库 Secret `NIFFLER_CONFIG_JSON` 写入 `settings.db`（持久化在 `ce-data` 卷），不落 `.env`、不进镜像。

## 一次性准备

1. 在仓库 **Settings → Secrets and variables → Actions** 配置：
   - `TEST01_HOST` = `123.253.224.101`
   - `TEST01_USERNAME` = `ops`
   - `TEST01_PORT` = `22`
   - `TEST01_SSH_KEY` = 本地 `~/.ssh/niffler_test_actions_ed25519` 私钥（对应 `niffler-test-deploy` 的 `authorized_keys`）
   - `NIFFLER_CONFIG_JSON` = niffler 网关配置（见下）
2. 确认 GitHub 公共 runner 能连到 `test01:22`。若 `test01` 只对你本机开放，
   改在 `test01` 上装一个 **self-hosted runner**（主动连 GitHub，无需入站 SSH），
   并把 workflow 的 `runs-on: ubuntu-latest` 换成该 runner 的 label。
3. 确保 `test01` 上 8780/8080 端口未被占用（或改 `docker-compose.yml` 的 `ST_*_PORT`）。

## `NIFFLER_CONFIG_JSON` 格式

```json
{
  "base_url": "https://niffler-test.123.253.224.101.sslip.io",
  "api_key": "<niffler key>",
  "defaults": {
    "text": "<逻辑模型名>",
    "vision": "<逻辑模型名>",
    "image": "<逻辑模型名>",
    "video": "<逻辑模型名>",
    "audio": "<逻辑模型名>"
  },
  "overrides": {},
  "embedding_model": "",
  "embedding_dimensions": 0,
  "embedding_batch_size": 10
}
```

`base_url` 会被归一化为带 `/v1` 的地址；`defaults.text` 为必填，其余按需。
静态 `api_key` 在无用户会话场景下即为生效凭据。

## 部署 / 回滚

- 部署：在功能分支改代码 → 开 PR 到 `test` → 合并。查看 Actions 日志确认
  transfer → build → niffler 注入 → `docker compose ps` healthy。
- 验证：`docker compose -f /opt/dramaclaw/docker-compose.yml logs api`，
  浏览器开 `http://123.253.224.101:8080`。
- 回滚：`ssh niffler-test-deploy@123.253.224.101` 后 `cd /opt/dramaclaw && docker compose down`（旧卷保留，
  重装即回退到上次镜像）。
