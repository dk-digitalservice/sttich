# Packages of the sttich flake.
#
# sttich itself is not built by Nix: its Python environment comes from uv.lock
# and is created on first start in a state directory (the CUDA wheels that
# Pascal GPUs need are not in nixpkgs). What Nix provides is the pinned source,
# Python 3.11, ffmpeg and the runtime libraries of the wheels.
{ pkgs }:
let
  inherit (pkgs) lib;

  # Only what the server and the CLI need: docs or tests changing do not
  # change this store path, so services do not restart for them.
  src = lib.fileset.toSource {
    root = ../.;
    fileset = lib.fileset.unions [ ../sttich ../pyproject.toml ../uv.lock ];
  };

  # Runs `python -m <module>` in a venv synced from uv.lock.
  #   STTICH_STATE_DIR  where the venv lives (default: $XDG_STATE_HOME/sttich)
  #   STTICH_EXTRAS     uv extras, space-separated
  #                     (default: "server faster-whisper moonshine"; add "gpu"
  #                     for CUDA)
  # The first start downloads Python wheels; later starts are a quick no-op
  # check. Models are downloaded on first use to ~/.cache/sttich/models.
  runner = name: module: pkgs.writeShellApplication {
    inherit name;
    runtimeInputs = [ pkgs.uv pkgs.ffmpeg-headless ];
    text = ''
      state=''${STTICH_STATE_DIR:-''${XDG_STATE_HOME:-$HOME/.local/state}/sttich}
      mkdir -p "$state"
      export UV_PROJECT_ENVIRONMENT="$state/venv"
      export UV_PYTHON=${pkgs.python311}/bin/python3.11
      export UV_PYTHON_DOWNLOADS=never
      export SSL_CERT_FILE=''${SSL_CERT_FILE:-${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt}
      export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
      extras=()
      for e in ''${STTICH_EXTRAS:-server faster-whisper moonshine}; do
        extras+=(--extra "$e")
      done
      uv sync --frozen --no-dev --no-install-project --quiet \
        --project ${src} "''${extras[@]}"
      site="$state/venv/lib/python3.11/site-packages"
      # cuBLAS/cuDNN from the gpu extra and the driver's libcuda (NixOS:
      # /run/opengl-driver/lib); harmless when absent.
      export LD_LIBRARY_PATH="$site/nvidia/cublas/lib:$site/nvidia/cudnn/lib:/run/opengl-driver/lib:${lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
      cd ${src}
      exec "$state/venv/bin/python" -m ${module} "$@"
    '';
  };

  setDefaults = env: lib.concatStringsSep " " (lib.mapAttrsToList
    (k: v: "--set-default ${k} ${lib.escapeShellArg v}") env);

  dictateDeps = with pkgs; [
    bash coreutils curl findutils gawk gnugrep gnused jq libnotify pipewire
    playerctl procps sway systemd util-linux wireplumber wl-clipboard wtype
  ];
in
{
  # `sttich` (meeting transcription CLI) and `sttich-server`.
  sttich = pkgs.symlinkJoin {
    name = "sttich";
    paths = [ (runner "sttich" "sttich.cli") (runner "sttich-server" "sttich.server") ];
    meta = {
      description = "Local speech-to-text: meeting transcription and dictation server";
      license = lib.licenses.mit;
      mainProgram = "sttich-server";
      platforms = lib.platforms.linux;
    };
  };

  # Dictation client for sway (Wayland): sttich-dictate, sttich-toggle,
  # sttich-paste, sttich-waybar. The scripts call each other by their path, so
  # they stay together in libexec.
  # Override with `env` to bake settings into the wrappers, e.g.
  #   sttich-dictate.override { env.STTICH_DICTATE_URLS = "http://gpu:9001 http://127.0.0.1:9001"; }
  # (defaults only: a variable set in the environment still wins).
  sttich-dictate = lib.makeOverridable ({ env ? { } }: pkgs.stdenvNoCC.mkDerivation {
    pname = "sttich-dictate";
    version = "0.1.0";
    src = ../clients/wayland;
    nativeBuildInputs = [ pkgs.makeWrapper ];
    buildInputs = [ pkgs.bash ];
    installPhase = ''
      runHook preInstall
      mkdir -p $out/libexec/sttich $out/bin $out/share/sttich-dictate
      for s in dictate toggle paste waybar; do
        install -m755 sttich-$s.sh $out/libexec/sttich/
        wrapProgram $out/libexec/sttich/sttich-$s.sh \
          --prefix PATH : ${lib.makeBinPath dictateDeps} ${setDefaults env}
        ln -s $out/libexec/sttich/sttich-$s.sh $out/bin/sttich-$s
      done
      cp -r examples $out/share/sttich-dictate/
      runHook postInstall
    '';
    meta = {
      description = "Dictation client for sttich-server on sway";
      license = lib.licenses.mit;
      mainProgram = "sttich-toggle";
      platforms = lib.platforms.linux;
    };
  }) { };

  # glossary-report and glossary-review (Python standard library only).
  # Override with `server` to bake in the server address (STTICH_SERVER
  # default), e.g. glossary-tools.override { server = "http://gpu:9001"; }.
  # share/sttich-glossary/glossary-review-command.md is the Claude Code slash
  # command (command-header.md + agent.md).
  glossary-tools = lib.makeOverridable ({ server ? null }: pkgs.stdenvNoCC.mkDerivation {
    pname = "sttich-glossary-tools";
    version = "0.1.0";
    src = ../tools/glossary;
    nativeBuildInputs = [ pkgs.makeWrapper ];
    buildInputs = [ pkgs.python3 ];
    installPhase = ''
      runHook preInstall
      install -Dm755 glossary_report.py $out/bin/glossary-report
      install -Dm755 glossary_review.py $out/bin/glossary-review
      install -Dm644 -t $out/share/sttich-glossary agent.md rule.md command-header.md
      cat command-header.md agent.md > $out/share/sttich-glossary/glossary-review-command.md
      runHook postInstall
    '';
    postFixup = lib.optionalString (server != null) ''
      for b in glossary-report glossary-review; do
        wrapProgram $out/bin/$b --set-default STTICH_SERVER ${lib.escapeShellArg server}
      done
    '';
    meta = {
      description = "Report misheard names to the sttich candidate box and review it";
      license = lib.licenses.mit;
      platforms = lib.platforms.linux;
    };
  }) { };
}
