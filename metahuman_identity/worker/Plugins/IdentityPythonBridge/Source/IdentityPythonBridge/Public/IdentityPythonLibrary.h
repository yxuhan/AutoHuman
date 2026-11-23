#pragma once

#include "Kismet/BlueprintFunctionLibrary.h"
#include "IdentityPythonLibrary.generated.h"

class UMetaHumanIdentityPose;
class UMetaHumanIdentityPromotedFrame;
class UTexture2D;
class UMetaHumanCharacter;
class UMetaHumanIdentityFace;
class UStaticMesh;
class USceneCaptureComponent2D;
class UMaterialInterface;

UCLASS()
class IDENTITYPYTHONBRIDGE_API UIdentityPythonLibrary : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    UFUNCTION(BlueprintCallable, Category="MetaHuman|Python")
    static FString GetAppearancePaletteJson();

    UFUNCTION(BlueprintCallable, Category="Identity|Python")
    static FIntPoint GetTrackerImageSize();

    UFUNCTION(BlueprintCallable, Category="Identity|Python")
    static bool InitializeFrameMarkers(UMetaHumanIdentityPose* Pose, UMetaHumanIdentityPromotedFrame* Frame);

    UFUNCTION(BlueprintCallable, Category="Identity|Python")
    static bool EnsureTrackerReady(UMetaHumanIdentityPose* Pose);

    UFUNCTION(BlueprintCallable, Category="Identity|Python")
    static FString GetFrameContoursJson(UMetaHumanIdentityPromotedFrame* Frame);

    UFUNCTION(BlueprintCallable, Category="MetaHuman|Tracking")
    static bool SetEyeCrease(UMetaHumanIdentityPromotedFrame* Frame, bool bLeft, const TArray<FVector2D>& Points);

    // Ordered template vertex IDs for projecting the actual solved neutral pose.
    UFUNCTION(BlueprintCallable, Category="Identity|Python")
    static FString GetEyeLandmarkVertexIdsJson();

    // Python exposes residency requests, but not actual resident mip counts.
    UFUNCTION(BlueprintCallable, Category="Rendering|Python")
    static FString GetTextureStreamingStatus(const TArray<UTexture2D*>& Textures);

    // Export the fitted character, not the generic archetype or Identity scan.
    UFUNCTION(BlueprintCallable, Category="MetaHuman|Python")
    static FString ExportCharacterFaceObj(UMetaHumanCharacter* Character, const FString& Filename, int32 MaterialIndex = 0);

    UFUNCTION(BlueprintCallable, Category="MetaHuman|Python")
    static FString ExportCharacterBodyObj(UMetaHumanCharacter* Character, const FString& Filename, int32 MaterialIndex = 0);

    UFUNCTION(BlueprintCallable, Category="MetaHuman|Python")
    static FString BakeBaseColor(UMaterialInterface* Material, const FString& Filename, UMetaHumanCharacter* Character, bool Body, int32 Size = 2048);

    UFUNCTION(BlueprintCallable, Category="MetaHuman|Python")
    static FString GetIdentityAlignmentJson(UMetaHumanIdentityFace* Face, UMetaHumanCharacter* Character);

    UFUNCTION(BlueprintCallable, Category="MetaHuman|Python")
    static FString GetStaticMeshPositionsJson(UStaticMesh* Mesh);

    UFUNCTION(BlueprintCallable, Category="Rendering|Python")
    static bool ConfigureCompareCapture(USceneCaptureComponent2D* Capture, int32 Width, int32 Height,
        double Fx, double Fy, double Cx, double Cy);

    // Read linear GBuffer BaseColor, encode sRGB exactly once, mask using scene depth.
    UFUNCTION(BlueprintCallable, Category="Rendering|Python")
    static FString ExportBaseColorPng(USceneCaptureComponent2D* Capture, const FString& Filename);
};
