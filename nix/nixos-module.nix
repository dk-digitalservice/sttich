# NixOS module: sttich-server as a system service.
#
#   services.sttich-server = {
#     enable = true;            # faster-whisper with CUDA by default
#     openFirewall = true;      # LAN/VPN only: there is no authentication
#     glossary.enable = true;
#     candidates.enable = true;
#   };
#
# State (venv, uv cache, models, glossary, candidate box) lives in
# /var/lib/sttich. The first start downloads Python wheels (~1.5 GB with CUDA)
# and the model; later starts are offline.
self:
{ config, lib, pkgs, ... }:
let
  cfg = config.services.sttich-server;
  state = "/var/lib/sttich";
  glossaryFile = "${state}/glossary/glossary.txt";
  candidatesFile = "${state}/candidates/candidates.jsonl";
in
{
  options.services.sttich-server = with lib; {
    enable = mkEnableOption "sttich-server, a local speech-to-text server";

    package = mkOption {
      type = types.package;
      default = self.packages.${pkgs.stdenv.hostPlatform.system}.sttich;
      defaultText = literalExpression "sttich.packages.\${system}.sttich";
      description = "The sttich package (provides sttich-server).";
    };

    engine = mkOption {
      type = types.enum [ "faster-whisper" "parakeet" "moonshine" ];
      default = "faster-whisper";
      description = ''
        faster-whisper (GPU or CPU, best quality), parakeet (CPU only) or
        moonshine (CPU only, little RAM). See docs/architecture/asr-engine.md.
      '';
    };

    device = mkOption {
      type = types.enum [ "auto" "cuda" "cpu" ];
      default = "auto";
      description = "Device for faster-whisper. The CPU engines need auto or cpu.";
    };

    cuda = mkOption {
      type = types.bool;
      default = cfg.engine == "faster-whisper" && cfg.device != "cpu";
      defaultText = literalExpression ''engine == "faster-whisper" && device != "cpu"'';
      description = ''
        Install the cuBLAS/cuDNN wheels (uv extra "gpu"). Needs the NVIDIA
        driver (hardware.nvidia) on the host.
      '';
    };

    threads = mkOption {
      type = types.ints.positive;
      default = 4;
      description = "CPU threads for model, VAD and diarization.";
    };

    host = mkOption {
      type = types.str;
      default = "0.0.0.0";
      description = "Listen address. Use 127.0.0.1 if only this machine should reach it.";
    };

    port = mkOption {
      type = types.port;
      default = 9001;
    };

    openFirewall = mkOption {
      type = types.bool;
      default = false;
      description = ''
        Open the port in the firewall. There is no authentication: only do
        this on a trusted LAN or VPN interface.
      '';
    };

    glossary.enable = mkOption {
      type = types.bool;
      default = false;
      description = ''
        Proper-name glossary from ${glossaryFile} (created empty by you or by
        the first accepted candidate). See docs/architecture/glossary.md.
      '';
    };

    candidates.enable = mkOption {
      type = types.bool;
      default = false;
      description = ''
        Candidate box at ${candidatesFile}: clients report misheard names,
        accepted entries are written to the glossary file. Needs
        glossary.enable. See docs/architecture/candidates.md.
      '';
    };

    extraArgs = mkOption {
      type = types.listOf types.str;
      default = [ ];
      description = "Further arguments for sttich-server.";
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = !cfg.candidates.enable || cfg.glossary.enable;
        message = "services.sttich-server.candidates.enable needs glossary.enable.";
      }
      {
        assertion = cfg.engine == "faster-whisper" || cfg.device != "cuda";
        message = "services.sttich-server: ${cfg.engine} only runs on the CPU (device auto or cpu).";
      }
    ];

    users.users.sttich = {
      isSystemUser = true;
      group = "sttich";
      home = state;
    };
    users.groups.sttich = { };

    networking.firewall.allowedTCPPorts = lib.mkIf cfg.openFirewall [ cfg.port ];

    systemd.services.sttich-server = {
      description = "sttich speech-to-text server";
      wantedBy = [ "multi-user.target" ];
      after = [ "network-online.target" ];
      wants = [ "network-online.target" ];
      environment = {
        HOME = state;
        STTICH_STATE_DIR = state;
        STTICH_EXTRAS = lib.concatStringsSep " " (
          [ "server" ]
          ++ lib.optional (cfg.engine == "faster-whisper") "faster-whisper"
          ++ lib.optional (cfg.engine == "moonshine") "moonshine"
          ++ lib.optional cfg.cuda "gpu");
        UV_CACHE_DIR = "${state}/uv-cache";
      };
      serviceConfig = {
        User = "sttich";
        Group = "sttich";
        StateDirectory = [ "sttich" ]
          ++ lib.optional cfg.glossary.enable "sttich/glossary"
          ++ lib.optional cfg.candidates.enable "sttich/candidates";
        ExecStart = lib.escapeShellArgs ([
          (lib.getExe' cfg.package "sttich-server")
          "--engine" cfg.engine
          "--device" cfg.device
          "--threads" (toString cfg.threads)
          "--host" cfg.host
          "--port" (toString cfg.port)
        ]
        ++ lib.optionals cfg.glossary.enable [ "--glossary-file" glossaryFile ]
        ++ lib.optionals cfg.candidates.enable [ "--candidates-file" candidatesFile ]
        ++ cfg.extraArgs);
        # The first start downloads wheels and the model.
        TimeoutStartSec = "20min";
        Restart = "on-failure";
        RestartSec = "10s";
        NoNewPrivileges = true;
        PrivateTmp = true;
        ProtectSystem = "strict";
        ProtectHome = true;
      };
    };
  };
}
