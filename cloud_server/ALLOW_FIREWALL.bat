@echo off
rem Right-click this file and choose "Run as administrator". Needed once.
rem It lets devices of the local network reach the cloud server on TCP port 9000 and UDP port 9001.
netsh advfirewall firewall delete rule name="TIDE cloud server" >nul 2>&1
netsh advfirewall firewall add rule name="TIDE cloud server" dir=in action=allow protocol=TCP localport=9000 remoteip=localsubnet
netsh advfirewall firewall add rule name="TIDE cloud server" dir=in action=allow protocol=UDP localport=9001 remoteip=localsubnet
echo.
echo If you see "Ok." twice, the ports are open. If not, start this file as administrator.
pause
