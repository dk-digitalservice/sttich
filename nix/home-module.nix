# home-manager module: local sttich-server on demand and the dictation client.
#
#   services.sttich-server.enable = true;   # CPU server, started by the client
#   programs.sttich-dictate = {
#     enable = true;
#     urls = [ "http://gpu-server:9001" "http://127.0.0.1:9001" ];
#   };
#
# Key bindings and the waybar module stay in your own configuration (use
# programs.sttich-dictate.finalPackage for the paths); examples
# are in clients/wayland/examples (also in the package under
# share/sttich-dictate/examples).
self:
{ config, lib, pkgs, ... }:
let
  system = pkgs.stdenv.hostPlatform.system;
  server = config.services.sttich-server;
  dictate = config.programs.sttich-dictate;
in
{
  options = with lib; {
    services.sttich-server = {
      enable = mkEnableOption ''
        a local sttich-server as a systemd user service. It is not started at
        login; the dictation client starts it when needed and stops it again
        after an idle time
      '';

      package = mkOption {
        type = types.package;
        default = self.packages.${system}.sttich;
        defaultText = literalExpression "sttich.packages.\${system}.sttich";
      };

      engine = mkOption {
        type = types.enum [ "parakeet" "moonshine" ];
        default = "parakeet";
        description = "parakeet (~1.4 GB RAM) or moonshine (~250 MB RAM, German only).";
      };

      threads = mkOption {
        type = types.ints.positive;
        default = 4;
      };

      port = mkOption {
        type = types.port;
        default = 9001;
      };

      glossaryFile = mkOption {
        type = types.nullOr types.str;
        default = null;
        example = "%h/.config/sttich/glossary.txt";
        description = "Glossary file (systemd specifiers like %h allowed).";
      };

      memoryMax = mkOption {
        type = types.str;
        default = if server.engine == "moonshine" then "1G" else "4G";
        defaultText = literalExpression ''if engine == "moonshine" then "1G" else "4G"'';
      };
    };

    programs.sttich-dictate = {
      enable = mkEnableOption "the sttich dictation client for sway";

      package = mkOption {
        type = types.package;
        default = self.packages.${system}.sttich-dictate;
        defaultText = literalExpression "sttich.packages.\${system}.sttich-dictate";
      };

      urls = mkOption {
        type = types.listOf types.str;
        default = [ "http://127.0.0.1:${toString server.port}" ];
        defaultText = literalExpression ''[ "http://127.0.0.1:9001" ]'';
        description = ''
          Servers in order of preference; a local address (127.0.0.1) last
          starts services.sttich-server on demand.
        '';
      };

      language = mkOption {
        type = types.str;
        default = "de";
      };

      settings = mkOption {
        type = types.attrsOf types.str;
        default = { };
        example = literalExpression ''{ STTICH_DICTATE_PASTE = "/path/to/my-paste.sh"; STTICH_DICTATE_REMOTE_TIMEOUT = "5"; }'';
        description = ''
          Further STTICH_DICTATE_* variables (see the header of
          sttich-dictate.sh), baked into the commands as defaults.
        '';
      };

      finalPackage = mkOption {
        type = types.package;
        readOnly = true;
        description = ''
          The client with urls, language and settings baked in. Use it in key
          bindings, e.g. "''${config.programs.sttich-dictate.finalPackage}/bin/sttich-toggle".
        '';
      };

      glossaryTools = mkOption {
        type = types.bool;
        default = false;
        description = "Also install glossary-report and glossary-review.";
      };

      glossaryServer = mkOption {
        type = types.str;
        default = builtins.head dictate.urls;
        defaultText = literalExpression "builtins.head urls";
        description = "Server with the candidate box, for the glossary tools.";
      };
    };
  };

  config = lib.mkMerge [
    (lib.mkIf server.enable {
      systemd.user.services.sttich-server = {
        Unit.Description = "sttich-server, local (${server.engine}, CPU), on demand";
        Service = {
          ExecStart = lib.escapeShellArgs ([
            (lib.getExe' server.package "sttich-server")
            "--engine" server.engine
            "--device" "cpu"
            "--host" "127.0.0.1"
            "--port" (toString server.port)
            "--threads" (toString server.threads)
          ] ++ lib.optionals (server.glossaryFile != null) [ "--glossary-file" server.glossaryFile ]);
          Environment = [
            "STTICH_STATE_DIR=%h/.local/state/sttich-server"
            "STTICH_EXTRAS=server${lib.optionalString (server.engine == "moonshine") " moonshine"}"
          ];
          MemoryMax = server.memoryMax;
        };
      };
    })

    {
      programs.sttich-dictate.finalPackage = dictate.package.override {
        env = {
          STTICH_DICTATE_URLS = lib.concatStringsSep " " dictate.urls;
          STTICH_DICTATE_LANGUAGE = dictate.language;
        } // dictate.settings;
      };
    }

    (lib.mkIf dictate.enable {
      home.packages = [ dictate.finalPackage ]
        ++ lib.optional dictate.glossaryTools
          (self.packages.${system}.glossary-tools.override { server = dictate.glossaryServer; });
    })
  ];
}
