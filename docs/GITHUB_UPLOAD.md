# 首次将 UniCSI 上传到 GitHub

本指南适用于已经初始化、分支为 `main`、文件已暂存且没有提交记录的独立发布仓库。所有命令都在 **UniCSI 发布目录** 中执行。若发布目录位于另一个 Git 项目内，只操作内层仓库。

## 1. 确认所在仓库

在 UniCSI 目录打开终端，执行以下命令。

```bash
pwd
git rev-parse --show-toplevel
git status --short --branch
git remote -v
```

前两行应指向同一个 UniCSI 目录。状态应显示 `main` 尚无提交，待上传文件左侧为 `A`，远程列表应为空。若看到原项目的远程地址，先检查所在目录，保留原远程配置。

## 2. 核对发布内容

```bash
git diff --cached --stat
git diff --cached --check
git diff --cached -- README.md LICENSE NOTICE CONTRIBUTING.md
git ls-files
git var GIT_AUTHOR_IDENT
git var GIT_COMMITTER_IDENT
```

- 确认署名和提交邮箱适合公开。需要更改时，可用 `git config --local user.name` 和 `git config --local user.email` 分别设置本仓库的姓名和邮箱，命令末尾加上对应的值。
- 核对 [LICENSE](../LICENSE) 和 [NOTICE](../NOTICE)，确认有权发布代码、划分清单和元数据。第三方数据集按各自条款获取。
- 检查文件清单中是否混入密钥、机器配置、训练日志、模型权重或原始数据。保留 `module/data/` 下的加载代码。含样本标识的 `data_separation_files/` 目录只保留在本地。
- 若修改了发布文件，逐项执行 `git add -- 文件路径` 并重新检查。首次提交前可用 `git rm --cached -- 文件路径` 将误加的文件移出暂存区，保留本地副本。

以下检查只使用 Python 标准库，无需训练模型。

```bash
python -m unittest test.test_release -v
```

## 3. 创建空仓库并首次推送

进入 [GitHub 新建仓库页面](https://github.com/new)，选择账号或组织，仓库名建议使用 `UniCSI`。核对可见性，若仍在审查发布内容，可先选 Private。保持 README、.gitignore 和许可证初始化选项关闭，这些文件已在本地准备好。

在 GitHub 仓库页面复制 HTTPS 或 SSH 地址。下面的命令适用于 macOS 的 zsh 和 Bash。逐行执行，在提示处粘贴地址。请使用不含令牌的仓库地址。

```bash
git commit -m "Initial release of UniCSI"
printf 'GitHub repository URL: '
read -r repo_url
git remote add origin "$repo_url"
git remote -v
```

确认获取和推送地址都指向刚创建的 GitHub 仓库，再执行推送。

```bash
git push -u origin main
git status --short --branch
git rev-parse HEAD
git ls-remote origin refs/heads/main
```

最后两条命令显示的提交哈希应一致。打开 GitHub 仓库首页，检查默认分支、可见性、README、许可证和贡献指南。

## 常见问题

| 现象 | 处理方式 |
| --- | --- |
| 提示 `origin already exists` | 重新核对仓库根目录和 `git remote -v`。若地址正确，跳过添加远程这一步。若地址属于其他项目，停止推送并检查目录。 |
| 提示 `src refspec main does not match any` | 用 `git branch --show-current` 和 `git log -1` 检查分支和首次提交是否成功。 |
| 提示 `non-fast-forward` 或 `fetch first` | 远程已有提交。用 `git fetch origin` 和 `git log --oneline --graph --all` 核对历史，保留已有内容，避免强制推送。 |
| 认证失败 | 核对账号的仓库写入权限，以及所选地址对应的 [GitHub 认证方式](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/about-authentication-to-github)。 |

更多说明见 [GitHub 官方导入指南](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)。
