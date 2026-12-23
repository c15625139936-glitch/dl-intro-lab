# 怎么启用 CI

GitHub 的反 OAuth token 默认没有 `workflow` 权限，所以 `ci.yml` 没有直接放到
`.github/workflows/` 下（推送会被拒）。启用只需两步：

1. 在本地仓库执行：
   ```bash
   mkdir -p .github/workflows && cp ci/ci.yml .github/workflows/gates.yml
   ```
2. 用**你自己的账号**（有 workflow 权限的 PAT 或网页上传）提交并推送：
   ```bash
   git add .github/workflows/gates.yml
   git commit -m "add CI: 62 gates"
   git push
   ```

推上去之后每次 push 都会跑全部 62 个 gate，红了就是红了。
